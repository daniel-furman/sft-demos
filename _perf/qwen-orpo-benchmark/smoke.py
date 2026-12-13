"""Run one Qwen4 ORPO training step on one FP8-capable GPU."""

import argparse
import math
import time
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration, set_seed
from trl.experimental.orpo import ORPOConfig, ORPOTrainer

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
MODEL_REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
TOKENIZER_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
MAX_LENGTH = 1024


def smoke_pair(tokenizer):
    data = load_dataset(
        "mlabonne/orpo-dpo-mix-40k", split="train",
        revision="0f72511202b8f093e9be60e1683d84b046062e36",
    )
    # Row 345 of the original seeded training split. Both branches fill 1,024 tokens.
    pair = data[18928]
    history = pair["chosen"][:-1]
    if history != pair["rejected"][:-1]:
        raise ValueError("The chosen and rejected responses have different prompts")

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
            raise ValueError(f"The {side} sequence does not start with the shared prompt")
        row[side] = full[len(prompt):]
        expected[side] = ids
    return Dataset.from_list([row]), prefix, expected


def check_tokens(row, prefix, expected):
    if not 0 < len(prefix) <= 512 or expected["chosen"] == expected["rejected"]:
        raise ValueError("Check that the prompt contains 1–512 tokens and the responses differ after truncation")
    masked_prompt = [-100] * len(prefix)
    for side, ids in expected.items():
        if len(ids) != MAX_LENGTH or row[f"{side}_input_ids"] != ids:
            raise ValueError(f"Expected {MAX_LENGTH} {side} tokens matching the Qwen tokenizer")
        if row[f"{side}_labels"] != masked_prompt + ids[len(prefix):]:
            raise ValueError(f"The {side} mask must exclude only the shared prompt")


def make_trainer(model, tokenizer, data):
    return ORPOTrainer(
        model=model, processing_class=tokenizer, train_dataset=data,
        peft_config=LoraConfig(
            task_type="CAUSAL_LM", revision=MODEL_REVISION,
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=r".*\.layers\.\d+\.(self_attn\.[qkvo]_proj|linear_attn\.(in_proj_qkv|out_proj))",
        ),
        args=ORPOConfig(
            output_dir="outputs", max_steps=1, per_device_train_batch_size=1,
            learning_rate=2e-6,
            max_length=MAX_LENGTH, beta=0.1, disable_dropout=False,
            bf16=True, activation_checkpointing=True, optim="adamw_torch",
            remove_unused_columns=False, logging_nan_inf_filter=False,
            save_strategy="no", report_to="none",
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


def log_smoke(metrics, args):
    import wandb

    config = dict(
        model=MODEL, model_revision=MODEL_REVISION, gpu=torch.cuda.get_device_name(),
        max_length=MAX_LENGTH, lr=args.learning_rate, seed=args.seed,
    )
    # Log after timing. System samples taken now would describe an idle GPU.
    with wandb.init(
        project="qwen-orpo-benchmark", job_type="smoke", config=config,
        settings=wandb.Settings(x_disable_stats=True, disable_code=True),
    ) as run:
        run.log(metrics, step=1)


def adapter_card(repo_id):
    requirements = Path(__file__).with_name("requirements.txt").read_text().split()
    return f"""---
base_model: {MODEL}
library_name: peft
datasets:
- mlabonne/orpo-dpo-mix-40k
---
# Qwen4 ORPO adapter for a one-step smoke test

This LoRA adapter trained for one step on one preference pair. Use it to
check that PEFT can load the adapter on `{MODEL}`. We have not evaluated
model quality. RunPod provided compute credits.

## Install dependencies and sign in

Use one FP8-capable GPU, Python 3.12, uv and a driver that supports CUDA 13.2.
The base model download is about 60 GB. Sign in with an account that can
read this private repository.

```bash
uv venv --python 3.12
uv pip install {' '.join(requirements)}
source .venv/bin/activate
hf auth login
```

## Load the base model and attach the adapter

The tokenizer runs code from the pinned Qwen revision. The base model
and adapter load on GPU 0.

```python
import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen4-35B-A3B", revision="{TOKENIZER_REVISION}", trust_remote_code=True,
)
base = Qwen4MoeForConditionalGeneration.from_pretrained(
    "{MODEL}", revision="{MODEL_REVISION}",
    dtype=torch.bfloat16, device_map={{"": 0}}, experts_implementation="grouped_mm",
)
model = PeftModel.from_pretrained(base, "{repo_id}").eval()
```
"""


def upload_adapter(api, model, repo_id):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        model.save_pretrained(folder, save_embedding_layers=False)
        (folder / "README.md").write_text(adapter_card(repo_id))
        files = ["adapter_config.json", "adapter_model.safetensors", "README.md"]
        api.create_repo(repo_id, private=True)
        commit = api.upload_folder(repo_id=repo_id, folder_path=folder, allow_patterns=files)
        print(f"Adapter commit: {commit.commit_url}")
        remote = Path(api.snapshot_download(repo_id, revision=commit.oid, allow_patterns=files))
        for name in files:
            if (folder / name).read_bytes() != (remote / name).read_bytes():
                raise RuntimeError(f"The downloaded {name} differs from the uploaded file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wandb", action="store_true", help="Log a summary to Weights & Biases after training")
    parser.add_argument("--push-adapter", metavar="OWNER/REPO", help="Upload the adapter to a new private Hugging Face repository")
    args = parser.parse_args()
    if args.wandb and find_spec("wandb") is None:
        parser.error("Install W&B with uv pip install wandb==0.31.3")
    if args.push_adapter:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import validate_repo_id

        validate_repo_id(args.push_adapter)
        if "/" not in args.push_adapter:
            parser.error("--push-adapter requires OWNER/REPO")
        api = HfApi(token=True)
        if api.repo_exists(args.push_adapter):
            parser.error("Repository already exists. Choose an unused OWNER/REPO")

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("Make exactly one FP8-capable CUDA GPU visible")
    set_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen4-35B-A3B", revision=TOKENIZER_REVISION,
        trust_remote_code=True,
    )
    data, prefix, expected = smoke_pair(tokenizer)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        MODEL, revision=MODEL_REVISION,
        dtype=torch.bfloat16, device_map={"": 0}, experts_implementation="grouped_mm",
    )
    if any(not p.is_cuda for p in model.parameters()):
        raise RuntimeError("Some model weights are outside GPU memory")
    fp8 = sum(p.numel() for p in model.parameters() if p.dtype == torch.float8_e4m3fn)
    loaded = torch.cuda.memory_allocated() / 2**30
    print(f"Loaded {fp8 / 1e9:.2f}B FP8 weights, {loaded:.2f} GiB allocated")
    if fp8 < 50e9:
        raise RuntimeError("Check that the routed experts and n-gram embeddings loaded in FP8")

    trainer = make_trainer(model, tokenizer, data)
    check_tokens(trainer.train_dataset[0], prefix, expected)
    trainer.model.print_trainable_parameters()
    metrics = train_step(trainer)
    metrics.update(loaded_GiB=loaded, trainable_params=trainer.model.get_nb_trainable_parameters()[0])
    print(metrics)
    if args.wandb:
        log_smoke(metrics, trainer.args)
    if args.push_adapter:
        upload_adapter(api, trainer.model, args.push_adapter)


if __name__ == "__main__":
    main()
