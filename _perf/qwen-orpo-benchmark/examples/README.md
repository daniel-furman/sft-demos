# Fine-tune Qwen4 on one RunPod GPU

Train a LoRA adapter for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
on 1,000 preference pairs. The script detects your GPU, selects the tuned
settings below and saves the adapter locally. You can run it without
Hugging Face or Weights & Biases credentials.

## Run the example

[Deploy a PyTorch Pod](https://console.runpod.io/deploy?template=vm936006d3)
with **one H100 SXM or B300** and a driver that supports CUDA 13.2.
Set **container disk to 180 GB**. The first run downloads about 60 GB
of weights, more than the default 50 GB disk can hold.

Open a terminal in the directory containing [train.py](train.py) and
[requirements.txt](requirements.txt). To get a copy from GitHub, run
these commands on the Pod.

```bash
git clone --depth 1 --branch drf/b300-perf-runpod --sparse https://github.com/daniel-furman/sft-demos.git
cd sft-demos
git sparse-checkout set _perf/qwen-orpo-benchmark/examples
cd _perf/qwen-orpo-benchmark/examples
```

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) to install
the pinned dependencies and start training.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
export PYTORCH_ALLOC_CONF=expandable_segments:True
.venv/bin/python -u train.py
```

Look for `Trained 1,000 pairs` and the throughput for updates 2–50.
Copy `outputs/adapter/` off the Pod before stopping it. The directory
contains the adapter weights and configuration. Use the same Qwen4
base model to load them.

## What changes between GPUs?

Both GPUs make **50 updates of 20 pairs** in the same order. The H100
saves memory by recomputing intermediate results during backpropagation.
The B300 keeps those results in memory and processes more pairs at once.

| GPU | Pairs per pass | Passes per update | Activation checkpointing |
|---|---:|---:|---|
| H100 SXM 80 GB | 2 | 10 | On |
| B300 288 GB | 5 | 4 | Off |

The script uses fixed settings for each GPU. If you run out of memory,
check that you selected the right GPU and that no other process is using it.

## How much does training cost?

In the [full benchmark](https://github.com/daniel-furman/sft-demos/tree/drf/b300-perf-runpod/_perf/qwen-orpo-benchmark),
the H100 cost less at one pair per pass. With the settings above, the
B300 delivered **3.15× the sustained throughput at 33% lower estimated
GPU cost**. We ran each setting once per GPU.

| GPU | All 50 updates | Est. training cost | Tokens/s, updates 2–50 | Est. cost, updates 2–50 |
|---|---:|---:|---:|---:|
| H100 SXM | 732.52 s | $0.89 | 1,067 | $0.79 |
| B300 | 220.91 s | $0.57 | 3,361 | $0.53 |

The first update took 81.40 seconds on a fresh H100 session and 14.13
seconds in a reused B300 container. Compare the last two columns for the
same 694,949 tokens after that first update. We estimated GPU cost at
$4.39/hour for the H100 and $9.29/hour for the B300. Setup, evaluation,
export and storage fall outside these estimates.

## What does the script train?

Each prompt comes with a preferred answer and a rejected answer.
Odds Ratio Preference Optimization (ORPO) trains Qwen4 to favor the
preferred answer. Only the rank-16 LoRA adapter on the attention layers
changes. The base weights stay frozen.

The script uses 800 pairs from [ORPO-DPO-Mix](https://huggingface.co/datasets/mlabonne/orpo-dpo-mix-40k)
and 200 from [Anthropic helpful-base](https://huggingface.co/datasets/Anthropic/hh-rlhf).
It uses the same pinned [Qwen tokenizer code](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
and training order as the benchmark. The full benchmark also evaluates
100 held-out prompts. Neither tuned run clearly reduced loss on that set.

## Coming soon · A 10,000-pair adapter

We’ll share a separate Qwen4 LoRA adapter trained on one B300 with
conversations up to 4,096 tokens per branch. The Hugging Face model card
will include loading instructions, measured training cost, evaluation
results and three unedited replies.

[Daniel Furman](https://github.com/daniel-furman) · RunPod provided compute credits.
