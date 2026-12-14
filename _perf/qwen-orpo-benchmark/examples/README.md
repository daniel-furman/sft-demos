# Fine-tune Qwen4 on one RunPod GPU

Train a LoRA adapter for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
on 1,000 preference pairs. Each prompt and answer together fit within
1,024 tokens. The script detects your GPU, selects the tuned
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

## What did it cost to train on 1,000 pairs?

In the [original sft-demos benchmark](https://github.com/daniel-furman/sft-demos/tree/a39c55b4d81cbcc1284984b5470bbd0dc03661a7/_perf/qwen-orpo-benchmark),
the B300 delivered **3.15× the throughput at 33% lower estimated GPU cost**
than the H100 SXM over updates 2–50.

Running this standalone script in fresh containers gave the B300 2.52×
the throughput at 16% lower estimated GPU cost over the same updates.
Including the first update, the H100 cost less ($1.07 versus $1.23).

### Original benchmark

Including the first update, the B300 finished in under four minutes
for an estimated $0.57. The H100 took just over twelve minutes for $0.89.

| Measure | H100 SXM | B300 |
|---|---:|---:|
| Hourly GPU rate | $4.39 | $9.29 |
| Training time | 732.52 s | 220.91 s |
| Estimated training cost | $0.89 | $0.57 |
| Tokens per second, updates 2–50 | 1,067 | 3,361 |
| Estimated cost, updates 2–50 | $0.79 | $0.53 |

**Why exclude the first update when comparing speed?** It took 81.40
seconds on a restarted H100 Pod and 14.13 seconds in a reused B300
container. The remaining 49 updates covered the same 694,949 tokens on both GPUs.

At one pair per forward pass, the H100 cost less. Each setting ran
once per GPU. All cost estimates exclude setup, evaluation, export and storage.

## How did the standalone script compare?

Each GPU ran `train.py` once in a fresh container. The B300 finished
sooner. Its higher hourly rate outweighed the time saved over all 50 updates.

| Standalone run | H100 SXM | B300 |
|---|---:|---:|
| Training time | 877.20 s | 476.33 s |
| Estimated training cost | $1.07 | $1.23 |
| Tokens per second, updates 2–50 | 988 | 2,487 |
| Estimated cost, updates 2–50 | $0.86 | $0.72 |

The first update took 173.91 seconds on the H100 and 196.93 seconds on
the B300. A few later updates also took longer than in the original runs.
The logs don’t show why. Allow extra time for a fresh Pod.

Both runs completed 50 updates with finite losses. All 200 tensors
matched after each adapter reloaded on its GPU.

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

## Try the 10,000-pair adapter

[Download the Qwen4 LoRA adapter](https://huggingface.co/dfurman/Qwen4-35B-A3B-FP8-ORPO-10K)
to try it without training. This separate run used one B300 and allowed
4,096 tokens for the prompt and one answer combined. The model card
includes loading instructions, a loss curve and [three sample replies](https://huggingface.co/dfurman/Qwen4-35B-A3B-FP8-ORPO-10K#three-sample-replies).
Each prompt ran five times at high reasoning effort.

[Daniel Furman](https://github.com/daniel-furman) · RunPod provided compute credits.
