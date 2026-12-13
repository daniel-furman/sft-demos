"""Run one real, full-length ORPO update on a single FP8-capable GPU."""

import math
import time

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration, set_seed
from trl.experimental.orpo import ORPOConfig, ORPOTrainer

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
MAX_LENGTH = 1024


def smoke_pair(tokenizer):
    data = load_dataset(
        "mlabonne/orpo-dpo-mix-40k", split="train",
        revision="0f72511202b8f093e9be60e1683d84b046062e36",
    )
    train = data.shuffle(seed=42).select(range(1500)).train_test_split(test_size=0.01, seed=42)["train"]
    # Both responses fill the context, exercising the largest batch at microbatch 1.
    pair = train[345]
    history = pair["chosen"][:-1]
    if history != pair["rejected"][:-1]:
        raise ValueError("Mismatched preference prompts")

    def render(messages, generate=False, tokenize=False):
        return tokenizer.apply_chat_template(
            messages, enable_thinking=False, add_generation_prompt=generate, tokenize=tokenize
        )

    prompt = render(history, generate=True)
    prefix = render(history, generate=True, tokenize=True)
    row = {"prompt": prompt}
    expected = {}
    for side in ("chosen", "rejected"):
        full = render(pair[side])
        ids = render(pair[side], tokenize=True)[:MAX_LENGTH]
        if not full.startswith(prompt) or ids[:len(prefix)] != prefix:
            raise ValueError(f"Inconsistent {side} prompt")
        row[side] = full[len(prompt):]
        expected[side] = ids
    return Dataset.from_list([row]), prefix, expected


def check_tokens(row, prefix, expected):
    if not 0 < len(prefix) <= 512 or expected["chosen"] == expected["rejected"]:
        raise ValueError("Invalid prompt length or identical completions")
    for side, ids in expected.items():
        if len(ids) != MAX_LENGTH or row[f"{side}_input_ids"] != ids:
            raise ValueError(f"TRL changed the reference {side} token IDs")
        if row[f"{side}_labels"] != [-100] * len(prefix) + ids[len(prefix):]:
            raise ValueError(f"Invalid {side} preference mask")


def make_trainer(model, tokenizer, data):
    return ORPOTrainer(
        model=model, processing_class=tokenizer, train_dataset=data,
        peft_config=LoraConfig(
            task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=r".*\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|out_proj))",
        ),
        args=ORPOConfig(
            output_dir="outputs", max_steps=1, per_device_train_batch_size=1,
            gradient_accumulation_steps=1, learning_rate=2e-6, warmup_steps=0,
            max_length=MAX_LENGTH, beta=0.1, disable_dropout=False,
            bf16=True, activation_checkpointing=True, optim="adamw_torch",
            remove_unused_columns=False, logging_nan_inf_filter=False,
            save_strategy="no", eval_strategy="no", report_to="none",
        ),
    )


def main():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("Expose one FP8-capable CUDA GPU")
    set_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen4-35B-A3B", revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
        trust_remote_code=True,
    )
    data, prefix, expected = smoke_pair(tokenizer)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        MODEL, revision="96ea0a8503cae69ab63ba4710bce595e50d2998e",
        dtype=torch.bfloat16, device_map={"": 0}, experts_implementation="grouped_mm",
    )
    if any(not p.is_cuda for p in model.parameters()):
        raise RuntimeError("Model weights are offloaded")
    fp8 = sum(p.numel() for p in model.parameters() if p.dtype == torch.float8_e4m3fn)
    print(f"Loaded {fp8 / 1e9:.2f}B FP8 weights, {torch.cuda.memory_allocated()/2**30:.2f} GiB allocated")
    if fp8 < 50e9:
        raise RuntimeError("Expected FP8 experts and n-gram embeddings")

    trainer = make_trainer(model, tokenizer, data)
    check_tokens(trainer.train_dataset[0], prefix, expected)
    trainer.model.print_trainable_parameters()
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
    print(f"loss={result.training_loss:.5f} max_update={delta:.3g} train_s={seconds:.2f} "
          f"peak_allocated_GiB={torch.cuda.max_memory_allocated()/2**30:.2f} "
          f"peak_reserved_GiB={torch.cuda.max_memory_reserved()/2**30:.2f}")
    if result.global_step != 1 or not math.isfinite(result.training_loss) or not 0 < delta < math.inf:
        raise RuntimeError("Expected one finite ORPO step with a nonzero adapter update")


if __name__ == "__main__":
    main()
