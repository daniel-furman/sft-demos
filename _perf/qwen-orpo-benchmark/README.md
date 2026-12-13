# Qwen4 ORPO on one RunPod GPU

This smoke test checks whether one GPU can update LoRA adapters on
[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
without CPU or disk offload. It runs one optimizer step and saves no weights.

## Run

Use one H100 SXM 80 GB or B300 with Python 3.12, uv and a CUDA driver
compatible with the pinned PyTorch wheel. Allow 180 GB of local disk for
the environment, caches and checkpoint. Run from this directory.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python -u smoke.py
```

The first run downloads about 60 GB of weights. It executes the
[Qwen tokenizer code](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
at a pinned revision. The native FP8 checkpoint keeps the routed experts
and n-gram embeddings compressed. The optimizer uses PyTorch AdamW.

## What to check

The script selects a fixed pair from [ORPO-DPO-Mix](https://huggingface.co/datasets/mlabonne/orpo-dpo-mix-40k).
Both branches fill 1,024 tokens including the shared 204-token prompt.
It checks TRL's token IDs and preference masks against Qwen's tokenizer.

A pass requires one completed step, finite loss and a nonzero finite
update to an early LoRA adapter. Record the GPU, loss, update magnitude,
training seconds and peak allocated and reserved GiB. The first step
includes initialization and kernel compilation. Use a longer run for
throughput comparisons.

Save the terminal output before terminating the temporary Pod. Delete
any separate storage you created once the results are safe.

## H100 smoke result · December 13, 2026

One H100 SXM 80 GB completed the update with loss 1.46922 and a maximum
change of 2e-6 in the first LoRA B matrix. PyTorch allocated 55.18 GiB
after loading and peaked at 62.56 GiB allocated and 63.44 GiB reserved.
These figures exclude memory managed outside PyTorch.

The cold training call took 165.58 seconds. The successful Pod session
lasted about 575 seconds including setup and teardown, or approximately
$0.70 of GPU time at $4.39/hour, excluding storage. An earlier interrupted
setup added about $0.74. RunPod provided the compute credits.

Tested on `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` with driver
595.112.07. The isolated environment installed PyTorch 2.15.0+cu132.
TRL pulled in Datasets 5.2.0 and Accelerate 1.16.0 automatically.
