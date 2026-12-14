"""Shared model loading, ORPO training and adapter export."""

import json
import math
import time

import torch
from peft import LoraConfig
from transformers import Qwen4MoeForConditionalGeneration
from trl.experimental.orpo import ORPOConfig, ORPOTrainer

from .data import DATA_REVISION, HH_REVISION, MAX_LENGTH, TOKENIZER_REVISION

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
MODEL_REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
ATTENTION = "eager"
EXPERTS = "grouped_mm"


def load_model():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("Make exactly one FP8-capable CUDA GPU visible")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
        token=False,
        dtype=torch.bfloat16,
        device_map={"": 0},
        experts_implementation=EXPERTS,
        attn_implementation=ATTENTION,
    )
    if any(not p.is_cuda for p in model.parameters()):
        raise RuntimeError("Some model weights are outside GPU memory")
    fp8 = sum(p.numel() for p in model.parameters() if p.dtype == torch.float8_e4m3fn)
    loaded = torch.cuda.memory_allocated() / 2**30
    print(f"Loaded {fp8 / 1e9:.2f}B FP8 weights, {loaded:.2f} GiB allocated")
    if fp8 < 50e9:
        raise RuntimeError("Check that the routed experts and n-gram embeddings loaded in FP8")

    return model, loaded


class QwenORPOTrainer(ORPOTrainer):
    answer_only = False

    def concatenated_forward(self, model, batch):
        # TRL averages chosen NLL over tokens. Give each pair equal weight across microbatches.
        chosen, rejected, logits, other, nll, *extra = super().concatenated_forward(model, batch)
        if self.answer_only:
            # TRL already computed each masked answer's mean log probability.
            nll = -chosen.mean()
        elif len(chosen) > 1:
            del nll
            targets = batch["chosen_input_ids"][:, 1:].masked_fill(
                batch["chosen_attention_mask"][:, 1:] == 0, -100
            )
            nll = torch.stack(
                [
                    torch.nn.functional.cross_entropy(row[: len(ids)], ids)
                    for row, ids in zip(logits, targets, strict=True)
                ]
            ).mean()
        return chosen, rejected, logits, other, nll, *extra

    def _clip_grad_norm(self, model):
        # Single GPU, BF16. Refuse an invalid update before AdamW changes the weights.
        return torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            self.args.max_grad_norm,
            error_if_nonfinite=True,
        )

    @staticmethod
    def tokenize_row(row):
        # Preserve Qwen’s token boundaries and single end-of-turn token.
        return row


class BenchmarkTrainer(QwenORPOTrainer):
    def get_batch_loss_metrics(self, model, batch, train_eval="train"):
        loss, metrics = super().get_batch_loss_metrics(model, batch, train_eval)
        if train_eval == "eval":
            (pair_id,) = batch["pair_id"]
            self.scores[pair_id] = {
                "loss": loss.item(),
                "accuracy": metrics["eval_rewards/accuracies"],
                "nll_loss": metrics["eval_nll_loss"],
                "margin": metrics["eval_rewards/margins"],
            }
        return loss, metrics

    def training_step(self, model, inputs, num_items_in_batch=None):
        # The collator preserves each row ID. Count tokens from the unpadded source rows.
        self.order.extend(inputs.pop("pair_id"))
        loss = super().training_step(model, inputs, num_items_in_batch)
        if not torch.isfinite(loss).all():
            raise FloatingPointError(
                f"Nonfinite loss in the batch ending with pair {self.order[-1]}"
            )
        return loss


def make_trainer(
    model,
    tokenizer,
    data,
    *,
    trainer_cls=QwenORPOTrainer,
    microbatch=1,
    max_length=MAX_LENGTH,
    learning_rate=2e-6,
    activation_checkpointing=True,
    **options,
):
    return trainer_cls(
        model=model,
        processing_class=tokenizer,
        train_dataset=data,
        peft_config=LoraConfig(
            task_type="CAUSAL_LM",
            revision=MODEL_REVISION,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=r".*\.layers\.\d+\.(self_attn\.[qkvo]_proj|linear_attn\.(in_proj_qkv|out_proj))",
        ),
        args=ORPOConfig(
            output_dir="outputs",
            per_device_train_batch_size=microbatch,
            learning_rate=learning_rate,
            max_length=max_length,
            beta=0.1,
            disable_dropout=False,
            bf16=True,
            activation_checkpointing=activation_checkpointing,
            optim="adamw_torch",
            remove_unused_columns=False,
            logging_nan_inf_filter=False,
            save_strategy="no",
            report_to="none",
            **options,
        ),
    )


def train_step(trainer):
    # PEFT initializes LoRA B to zero. Check an early layer to exercise backward through the experts.
    first = next(p for name, p in trainer.model.named_parameters() if "lora_B" in name)
    before = first.detach().clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    delta = (first.detach() - before).abs().max().item()
    if (
        result.global_step != 1
        or not math.isfinite(result.training_loss)
        or not 0 < delta < math.inf
    ):
        raise RuntimeError(
            "Expected one step with finite loss and a finite, nonzero adapter update"
        )
    return dict(
        loss=result.training_loss,
        max_update=delta,
        train_s=seconds,
        peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
    )


def run_config(trainer):
    return dict(
        model=MODEL,
        model_revision=MODEL_REVISION,
        tokenizer_revision=TOKENIZER_REVISION,
        data_revision=DATA_REVISION,
        hh_revision=HH_REVISION,
        attention=ATTENTION,
        experts=EXPERTS,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        activation_checkpointing=trainer.args.activation_checkpointing,
        max_length=trainer.args.max_length,
        lr=trainer.args.learning_rate,
        seed=trainer.args.seed,
    )


def save_result(model, output, metrics, config):
    model.save_pretrained(output, save_embedding_layers=False)
    results = {"metrics": metrics, "config": config}
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Saved metrics and adapter to {output}")
