# Fine-tune Qwen4 on one RunPod GPU

Train a LoRA adapter for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
on 1,000 preference pairs. The script detects your GPU and applies the
settings below. It saves the adapter locally without requiring a Hugging Face
or Weights & Biases login.

## Run the example

[Deploy a PyTorch Pod](https://console.runpod.io/deploy?template=vm936006d3)
with **one H100 SXM or B300** and a driver that supports CUDA 13.2.
Set the **container disk to 180 GB**. The first run downloads about 60 GB
of weights, which won’t fit on the default 50 GB disk.

Open a terminal on the Pod. If you already have [train.py](train.py) and
[requirements.txt](requirements.txt), go to their directory. Otherwise,
download both files from GitHub.

```bash
mkdir qwen4-orpo && cd qwen4-orpo
src=https://raw.githubusercontent.com/daniel-furman/sft-demos/3c78004027d95d4d3213f506143ded10348bccd7/_perf/qwen-orpo-benchmark/examples
curl -fLO "$src/train.py"
curl -fLO "$src/requirements.txt"
```

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) to install
the pinned dependencies and start training.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
export PYTORCH_ALLOC_CONF=expandable_segments:True
.venv/bin/python -u train.py
```

When training finishes, look for `Trained 1,000 pairs` and the throughput for
updates 2–50. Copy `outputs/adapter/` to your computer before stopping the Pod.
It contains the adapter weights and configuration. Load them with the same
Qwen4 base model.

## What changes between GPUs?

Both GPUs process the pairs in the same order and make **50 updates of 20 pairs**.
The H100 saves memory by recomputing activations during backpropagation.
The B300 keeps them in memory and processes more pairs at once.

| GPU | Pairs per pass | Passes per update | Activation checkpointing |
|---|---:|---:|---|
| H100 SXM 80 GB | 2 | 10 | On |
| B300 288 GB | 5 | 4 | Off |

If you run out of memory, check the GPU model and make sure no other
process is using it.

## Throughput and cost after the first update

Each GPU ran this script once in a fresh container. Both processed 694,949
tokens over updates 2–50. The B300 delivered **2.52× the throughput at 16% lower estimated GPU cost per token**
than the H100 SXM.

| Updates 2–50 | H100 SXM | B300 |
|---|---:|---:|
| Hourly GPU rate | $4.39 | $9.29 |
| Training time | 703.29 s | 279.40 s |
| Tokens/s | 988 | 2,487 |
| Est. GPU cost | $0.86 | $0.72 |

The first optimizer update can include initialization and compilation.
The table excludes that update. Estimates cover training time only and
exclude Pod setup, export and storage.

## What does the script train?

Each prompt comes with a preferred answer and a rejected answer.
The prompt and either answer fit within 1,024 tokens. Odds Ratio Preference
Optimization (ORPO) trains Qwen4 to favor the preferred answer.
Only the rank-16 LoRA adapter on the attention layers changes.
The base weights stay frozen.

The script uses 800 pairs from [ORPO-DPO-Mix](https://huggingface.co/datasets/mlabonne/orpo-dpo-mix-40k)
and 200 from [Anthropic helpful-base](https://huggingface.co/datasets/Anthropic/hh-rlhf).
It uses the same pinned [Qwen tokenizer code](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
and training order as the benchmark. In separate evaluations on 100 held-out
prompts, these settings showed no clear reduction in ORPO loss.

## Try the 10,000-pair adapter

[Download the Qwen4 LoRA adapter](https://huggingface.co/dfurman/Qwen4-35B-A3B-FP8-ORPO-10K)
to try it without running the tutorial. This adapter trained on one B300
with up to 4,096 tokens for the prompt and one answer combined.

The model card includes loading instructions and a loss curve. It also shows
[three sample replies](https://huggingface.co/dfurman/Qwen4-35B-A3B-FP8-ORPO-10K#three-sample-replies)
from five runs per prompt at high reasoning effort.

[Daniel Furman](https://github.com/daniel-furman) · RunPod provided compute credits.

[Rent a B300 or H100 on RunPod](https://get.runpod.io/daniel-b300-dec2026).
If you sign up through this referral link, I earn a commission on your usage.
