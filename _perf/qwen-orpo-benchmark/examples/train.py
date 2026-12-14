"""Train a Qwen4 LoRA adapter on 1,000 pairs on one H100 SXM or B300."""

import math
import random
import re
import time
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from peft import LoraConfig
from transformers import (
    AutoTokenizer,
    Qwen4MoeForConditionalGeneration,
    TrainerCallback,
    set_seed,
)
from trl.experimental.orpo import ORPOConfig, ORPOTrainer

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
MODEL_REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
TOKENIZER_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
HH_REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
MAX_LENGTH = 1024
DATA_REVISION = "0f72511202b8f093e9be60e1683d84b046062e36"


def load_inputs():
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen4-35B-A3B",
        revision=TOKENIZER_REVISION,
        trust_remote_code=True,
        token=False,
    )
    data = load_dataset(
        "mlabonne/orpo-dpo-mix-40k",
        split="train",
        token=False,
        revision=DATA_REVISION,
    )
    return tokenizer, data


def encode_pair(tokenizer, pair):
    for messages in (pair["chosen"], pair["rejected"]):
        if len(messages) < 2 or any(not (m["content"] or "").strip() for m in messages):
            return None
        if messages[-1]["role"] != "assistant" or messages[-2]["role"] != "user":
            return None
    history = pair["chosen"][:-1]
    if history != pair["rejected"][:-1]:
        return None

    def encode(messages, generate=False):
        return tokenizer.apply_chat_template(
            messages, enable_thinking=False, add_generation_prompt=generate, tokenize=True
        )

    prompt = encode(history, generate=True)
    if len(prompt) > 512:
        return None
    if not prompt:
        raise ValueError("Empty prompt")
    row = {"prompt_input_ids": prompt, "prompt_attention_mask": [1] * len(prompt)}
    for side in ("chosen", "rejected"):
        ids = encode(pair[side])
        if ids[: len(prompt)] != prompt:
            raise ValueError(f"The {side} sequence does not start with the shared prompt")
        # The pinned template ends assistant turns with <|im_end|> followed by a newline.
        if ids[-2:] != [tokenizer.eos_token_id, 198]:
            raise ValueError(f"Unexpected {side} turn ending")
        if len(ids) > MAX_LENGTH:
            return None
        answer = ids[len(prompt) :]
        if not answer or answer == [tokenizer.eos_token_id, 198]:
            raise ValueError(f"Empty {side} response")
        row[f"{side}_input_ids"] = ids
        row[f"{side}_attention_mask"] = [1] * len(ids)
        labels = [-100] * len(prompt) + answer
        labels[-1] = -100  # Qwen scores the turn terminator but masks the following newline.
        row[f"{side}_labels"] = labels
    if row["chosen_labels"] == row["rejected_labels"]:
        return None
    return row


class QwenORPOTrainer(ORPOTrainer):
    def concatenated_forward(self, model, batch):
        # TRL averages chosen NLL over tokens. Give each pair equal weight across microbatches.
        chosen, rejected, logits, other, nll, *extra = super().concatenated_forward(model, batch)
        if len(chosen) > 1:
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

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Nonfinite training loss")
        return loss

    def _clip_grad_norm(self, model):
        # Single GPU, BF16. Refuse an invalid update before AdamW changes the weights.
        return torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            self.args.max_grad_norm,
            error_if_nonfinite=True,
        )

    @staticmethod
    def tokenize_row(row):
        # Keep Qwen’s native token boundaries and its single end-of-turn token.
        return row


def parse_dialogue(text):
    parts = re.split(r"\n\n(Human|Assistant):", text)
    if parts[0].strip() or len(parts) % 4 != 1:
        return []
    messages = []
    for i, (role, content) in enumerate(zip(parts[1::2], parts[2::2], strict=True)):
        if role != ("Human", "Assistant")[i % 2] or not content.strip():
            return []
        messages.append({"role": ("user", "assistant")[i % 2], "content": content.strip()})
    return messages


def helpful_data():
    path = hf_hub_download(
        "Anthropic/hh-rlhf",
        "helpful-base/train.jsonl.gz",
        repo_type="dataset",
        revision=HH_REVISION,
        token=False,
    )
    return load_dataset("json", data_files=path, split="train")


def training_pairs(tokenizer, data):
    # Reserve the benchmark's first 80 ORPO and 20 Anthropic prompts for evaluation.
    seen, rows = set(), []
    for source, reserve, count in ((data, 80, 800), (helpful_data(), 20, 200)):
        selected = 0
        for pair in source.shuffle(seed=42):
            if isinstance(pair["chosen"], str):
                pair = {key: parse_dialogue(pair[key]) for key in ("chosen", "rejected")}
            row = encode_pair(tokenizer, pair)
            if row is None:
                continue
            key = tuple(
                (m["role"], " ".join(m["content"].casefold().split())) for m in pair["chosen"][:-1]
            )
            if key in seen:
                continue
            seen.add(key)
            selected += 1
            if selected > reserve:
                rows.append(row)
            if selected == reserve + count:
                break
        else:
            raise ValueError("Insufficient eligible preference pairs")

    # Match the benchmark's tie order and shuffle complete optimizer updates.
    random.Random(42).shuffle(rows)
    rows.sort(key=lambda r: max(len(r["chosen_input_ids"]), len(r["rejected_input_ids"])))
    groups = [rows[i : i + 20] for i in range(0, len(rows), 20)]
    random.Random(42).shuffle(groups)
    return Dataset.from_list([row for group in groups for row in group])


def gpu_settings(name):
    if "H100 80GB HBM3" in name or "H100 SXM" in name:
        return 2, True
    if "B300" in name:
        return 5, False
    raise ValueError(f"Expected one H100 SXM or B300, found {name}")


class Timer(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 1:
            torch.cuda.synchronize()
            self.start = time.perf_counter()
        elif state.global_step == state.max_steps:
            torch.cuda.synchronize()
            self.seconds = time.perf_counter() - self.start


def main():
    set_seed(42)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Make exactly one GPU visible")
    gpu = torch.cuda.get_device_name()
    batch, checkpointing = gpu_settings(gpu)
    print(f"{gpu}: batch={batch}, accumulation={20 // batch}, checkpointing={checkpointing}")
    output = Path("outputs/adapter")
    if output.exists():
        raise FileExistsError("Move outputs/adapter before starting another run")
    tokenizer, data = load_inputs()
    train = training_pairs(tokenizer, data)
    lengths = [len(r["chosen_input_ids"]) + len(r["rejected_input_ids"]) for r in train]
    if (sum(lengths), sum(lengths[20:])) != (707841, 694949):
        raise ValueError("Token counts differ from the pinned benchmark")
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
        token=False,
        dtype=torch.bfloat16,
        device_map={"": 0},
        experts_implementation="grouped_mm",
        attn_implementation="eager",
    )
    trainer = QwenORPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train,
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
            seed=42,
            per_device_train_batch_size=batch,
            train_sampling_strategy="sequential",
            learning_rate=2e-6,
            max_length=MAX_LENGTH,
            beta=0.1,
            disable_dropout=False,
            bf16=True,
            activation_checkpointing=checkpointing,
            optim="adamw_torch",
            remove_unused_columns=False,
            logging_nan_inf_filter=False,
            save_strategy="no",
            report_to="none",
            max_steps=50,
            gradient_accumulation_steps=20 // batch,
            warmup_steps=2,
            lr_scheduler_type="linear",
            logging_steps=1,
        ),
    )
    timer = Timer()
    trainer.add_callback(timer)
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if result.global_step != 50 or not math.isfinite(result.training_loss):
        raise RuntimeError("Incomplete run or nonfinite training loss")
    if not all(torch.isfinite(p).all() for p in trainer.model.parameters() if p.requires_grad):
        raise RuntimeError("Nonfinite adapter weights")
    trainer.model.save_pretrained(output, save_embedding_layers=False)
    print(f"Trained 1,000 pairs in {elapsed:.2f} s. Saved {output}")
    print(f"Updates 2–50: {timer.seconds:.2f} s, {sum(lengths[20:]) / timer.seconds:,.0f} tokens/s")


if __name__ == "__main__":
    main()
