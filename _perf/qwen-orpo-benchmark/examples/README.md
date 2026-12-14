# Train a Qwen4 LoRA adapter on RunPod

Fine-tune [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
on 128 preference pairs. Transformers selects a batch size for your GPU.
You can run the example without service credentials.

[Deploy a PyTorch Pod](https://console.runpod.io/deploy?template=vm936006d3).
Choose one H100 SXM or B300, a driver that supports CUDA 13.2 and **180 GB of
container disk**. Run these commands beside `train.py`.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
export PYTORCH_ALLOC_CONF=expandable_segments:True
.venv/bin/python -u train.py
```

Look for `Trained 128 pairs` and copy `outputs/adapter/` off the Pod
before stopping it. Use a fresh directory for each run.

## What the script trains

The first run downloads about 60 GB of public weights and runs
[Qwen’s pinned tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
The script trains a rank-16 LoRA adapter on the attention layers for one
epoch. Odds Ratio Preference Optimization (ORPO) uses 102 pairs from
[ORPO-DPO-Mix](https://huggingface.co/datasets/mlabonne/orpo-dpo-mix-40k)
and 26 from [Anthropic helpful-base](https://huggingface.co/datasets/Anthropic/hh-rlhf).

## How batch selection works

Transformers starts with the eight longest pairs. On our H100 SXM, it
reduced the batch to two before the first update. The B300 used eight.
We verified all 200 adapter tensors after reloading each run. The cards
used different numbers of updates, so their times are not comparable.

If memory runs out after an update, lower `per_device_train_batch_size`
in `ORPOConfig` and restart from the base model.

Daniel Furman · RunPod provided compute credits.
