# Qwen4 ORPO on RunPod

**One H100 SXM 80 GB completed one training step.** PyTorch allocated
62.56 GiB at peak. The B300 test and the throughput comparison are pending.

The smoke test updates LoRA adapters on the attention layers of
[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
It uses Odds Ratio Preference Optimization (ORPO) to train on a chosen
response and a rejected response to the same prompt. All weights stay on the GPU.

## Set up the Pod

Use one H100 SXM, 180 GB of local disk, Python 3.12 and uv. We used
`runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` with NVIDIA driver
595.112.07. The virtual environment used PyTorch 2.15.0+cu132,
Datasets 5.2.0 and Accelerate 1.16.0.

From the repository root, install the dependencies.

```bash
cd _perf/qwen-orpo-benchmark
uv venv --python 3.12
uv pip install -r requirements.txt
```

## Run one step

The first run downloads about 60 GB of weights and executes
[Qwen’s tokenizer code at a pinned revision](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
The default command prints the metrics and saves no weights.

```bash
.venv/bin/python -u smoke.py
```

The script uses row 18,928 (zero-based) from [ORPO-DPO-Mix](https://huggingface.co/datasets/mlabonne/orpo-dpo-mix-40k).
Each sequence contains 1,024 tokens, including the shared 204-token prompt.
The test passes when the token IDs and masks match, the loss is finite
and the first LoRA B matrix changes by a finite, nonzero amount.

## Save results on the same run

Add either flag or both to the smoke command. The script exports results
after the timer stops. Supply credentials through RunPod secrets.

| Flag | What it saves | What you need |
|---|---|---|
| `--wandb` | A summary in the W&B project `qwen-orpo-benchmark` | Install W&B and set `WANDB_API_KEY` or `WANDB_MODE=offline` |
| `--push-adapter OWNER/REPO` | A LoRA adapter in a new private Hugging Face repository | Set a write-enabled `HF_TOKEN` and choose an unused repository name |

To save both, replace `YOUR_USERNAME` and run this command in place of the default.

```bash
uv pip install wandb==0.31.3
.venv/bin/python -u smoke.py --wandb --push-adapter YOUR_USERNAME/qwen4-orpo-smoke
```

W&B records loss, adapter change, training time, GPU memory and trainable
parameter count. The Hub upload includes the adapter weights, configuration
and a README with setup and reload instructions. The script downloads the
uploaded commit and compares all three files byte for byte.

Save the output and adapter commit URL. Copy or sync any offline W&B run
before you terminate the Pod and delete separate storage.

## H100 SXM results · December 13, 2026

| Measurement | Result |
|---|---:|
| ORPO loss | 1.46922 |
| Largest absolute change in the first LoRA B matrix | 2e-6 |
| Memory allocated after loading | 55.18 GiB |
| Peak memory allocated during training | 62.56 GiB |
| Peak memory reserved during training | 63.44 GiB |
| Training time including first-step compilation | 165.58 s |
| Pod time including setup and teardown | 575 s |

PyTorch reports only the memory it manages. The first step includes
kernel compilation, so we need more steps to measure sustained throughput.

RunPod provided compute credits. At $4.39/hour, we estimate $0.70 for the
successful session and $0.74 for an interrupted setup. The $1.44 total
excludes storage.
