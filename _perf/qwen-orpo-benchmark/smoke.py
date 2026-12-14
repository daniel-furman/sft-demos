"""Run one Qwen4 ORPO training step on one FP8-capable GPU."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration, set_seed
from trl.experimental.orpo import ORPOConfig, ORPOTrainer

from history import HH_REVISION, MAX_LENGTH, MixedPairs

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
MODEL_REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
TOKENIZER_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
ATTENTION = "eager"
EXPERTS = "grouped_mm"
DATA_REVISION = "0f72511202b8f093e9be60e1683d84b046062e36"


def load_inputs():
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen4-35B-A3B", revision=TOKENIZER_REVISION,
        trust_remote_code=True, token=False,
    )
    data = load_dataset(
        "mlabonne/orpo-dpo-mix-40k", split="train", token=False, revision=DATA_REVISION,
    )
    return tokenizer, data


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
            targets = batch["chosen_input_ids"][:, 1:].masked_fill(batch["chosen_attention_mask"][:, 1:] == 0, -100)
            nll = torch.stack([
                torch.nn.functional.cross_entropy(row[:len(ids)], ids)
                for row, ids in zip(logits, targets, strict=True)
            ]).mean()
        return chosen, rejected, logits, other, nll, *extra

    def _clip_grad_norm(self, model):
        # Single GPU, BF16. Refuse an invalid update before AdamW changes the weights.
        return torch.nn.utils.clip_grad_norm_(
            model.parameters(), self.args.max_grad_norm, error_if_nonfinite=True,
        )

    @staticmethod
    def tokenize_row(row):
        # Preserve Qwen’s token boundaries and single end-of-turn token.
        return row


def make_trainer(model, tokenizer, data, *, trainer_cls=QwenORPOTrainer, microbatch=1,
                 max_length=MAX_LENGTH, learning_rate=2e-6, activation_checkpointing=True, **options):
    return trainer_cls(
        model=model, processing_class=tokenizer, train_dataset=data,
        peft_config=LoraConfig(
            task_type="CAUSAL_LM", revision=MODEL_REVISION,
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=r".*\.layers\.\d+\.(self_attn\.[qkvo]_proj|linear_attn\.(in_proj_qkv|out_proj))",
        ),
        args=ORPOConfig(
            output_dir="outputs", per_device_train_batch_size=microbatch,
            learning_rate=learning_rate,
            max_length=max_length, beta=0.1, disable_dropout=False,
            bf16=True, activation_checkpointing=activation_checkpointing, optim="adamw_torch",
            remove_unused_columns=False, logging_nan_inf_filter=False,
            save_strategy="no", report_to="none", **options,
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
    if result.global_step != 1 or not math.isfinite(result.training_loss) or not 0 < delta < math.inf:
        raise RuntimeError("Expected one step with finite loss and a finite, nonzero adapter update")
    return dict(
        loss=result.training_loss, max_update=delta, train_s=seconds,
        peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
    )


def load_model():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("Make exactly one FP8-capable CUDA GPU visible")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        MODEL, revision=MODEL_REVISION, token=False,
        dtype=torch.bfloat16, device_map={"": 0}, experts_implementation=EXPERTS,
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


def run_config(trainer):
    return dict(
        model=MODEL, model_revision=MODEL_REVISION, tokenizer_revision=TOKENIZER_REVISION,
        data_revision=DATA_REVISION, hh_revision=HH_REVISION, attention=ATTENTION, experts=EXPERTS,
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        activation_checkpointing=trainer.args.activation_checkpointing,
        max_length=trainer.args.max_length, lr=trainer.args.learning_rate, seed=trainer.args.seed,
    )


def run_smoke():
    set_seed(42)
    tokenizer, data = load_inputs()
    pairs, manifest = MixedPairs(tokenizer, data).select("smoke")
    row = next(r for r in pairs if r["pair_id"] == 18928)
    if any(len(row[f"{side}_input_ids"]) != MAX_LENGTH for side in ("chosen", "rejected")):
        raise ValueError("Expected two full-length sequences")
    model, loaded = load_model()
    trainer = make_trainer(model, tokenizer, pairs, max_steps=1, gradient_accumulation_steps=2,
                           train_sampling_strategy="sequential")
    if list(trainer.train_dataset) != list(pairs):
        raise ValueError("Trainer changed the encoded preference pairs")
    trainer.model.print_trainable_parameters()
    metrics = train_step(trainer)
    metrics.update(loaded_GiB=loaded, trainable_params=trainer.model.get_nb_trainable_parameters()[0])
    print(metrics)
    return trainer.model, metrics, dict(run_config(trainer), manifest=manifest, accumulation=2)


def save_result(model, output, metrics, config):
    model.save_pretrained(output, save_embedding_layers=False)
    results = {"metrics": metrics, "config": config}
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"Saved metrics and adapter to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Save metrics and the LoRA adapter in a new local directory")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output directory")

    model, metrics, config = run_smoke()
    if args.output:
        save_result(model, args.output, metrics, config)


if __name__ == "__main__":
    main()
