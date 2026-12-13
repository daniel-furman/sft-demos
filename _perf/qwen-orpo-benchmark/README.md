# Qwen4 ORPO on one RunPod GPU

One H100 SXM 80 GB completed a full-length ORPO update on
[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
without CPU or disk offload. The smoke test trains attention LoRA adapters
for one step and saves no weights.

## Reproduce the test

Use one GPU, 180 GB of local disk, Python 3.12 and uv. We tested
`runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` with driver 595.112.07.
The virtual environment installs PyTorch 2.15.0+cu132. TRL installed
Datasets 5.2.0 and Accelerate 1.16.0 during the test.

From the repository root, run the following commands. The script executes
[pinned Qwen tokenizer code](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
and downloads about 60 GB of weights.

```bash
cd _perf/qwen-orpo-benchmark
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python -u smoke.py
```

Both responses in the fixed [ORPO-DPO-Mix](https://huggingface.co/datasets/mlabonne/orpo-dpo-mix-40k)
pair fill 1,024 tokens including the shared 204-token prompt. The script
checks token IDs and preference masks, then verifies finite loss and a
finite, nonzero update to the first LoRA B matrix. Save the output before
terminating the Pod and deleting any separate storage.

## H100 SXM results · December 13, 2026

| Measurement | Result |
|---|---:|
| Loss | 1.46922 |
| Maximum change in first LoRA B matrix | 2e-6 |
| PyTorch memory allocated after loading | 55.18 GiB |
| Peak allocated / reserved during training | 62.56 / 63.44 GiB |
| Cold training call, including kernel compilation | 165.58 s |

PyTorch memory figures exclude allocations outside PyTorch. Use warmed-up
steps for throughput comparisons. The B300 run is pending.

RunPod provided compute credits. At $4.39/hour, the successful 575-second
session cost about $0.70 in GPU time including setup and teardown.
An interrupted setup added about $0.74. Both estimates exclude storage.
