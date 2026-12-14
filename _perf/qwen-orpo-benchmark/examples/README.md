# Fine-tune Qwen4 on one RunPod GPU

Train a LoRA adapter for [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
on 128 preference pairs. The script picks a batch size for your GPU and
saves the adapter locally. You can run it without Hugging Face or
Weights & Biases credentials.

## Run the example

[Deploy a PyTorch Pod](https://console.runpod.io/deploy?template=vm936006d3)
with **one H100 SXM or B300** and a driver that supports CUDA 13.2.
Set **container disk to 180 GB**. The first run downloads about 60 GB
of weights, more than the default 50 GB disk can hold.

Open a terminal on the Pod. If you already have [train.py](train.py) and
[requirements.txt](requirements.txt), open their directory and skip this
first block.

```bash
mkdir qwen4-orpo && cd qwen4-orpo
src=https://raw.githubusercontent.com/daniel-furman/sft-demos/da0d28809b72a4cd9d77fd3bbb17695df31587e1/_perf/qwen-orpo-benchmark/examples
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

The script prints `Trained 128 pairs` and the batch size **before** it
saves the adapter. Wait for the command to finish, then check for both files.

```bash
ls -lh outputs/adapter/{adapter_config.json,adapter_model.safetensors}
```

Copy `outputs/adapter/` off the Pod, then stop the Pod. To use the adapter,
load it with the same Qwen4 base model.

## What did the 128-pair run cost?

The H100 cost about half as much as the B300 for this example. Training
took just over two minutes on each GPU. We ran a short training check
first, so a fresh Pod may take longer.

| GPU | Pairs per pass | Updates | Training time | Est. GPU cost |
|---|---:|---:|---:|---:|
| H100 SXM 80 GB | 2 | 16 | 139.4 s | $0.17 |
| B300 288 GB | 8 | 4 | 131.0 s | $0.34 |

We multiplied the training time reported by Transformers by each GPU’s
hourly rate ($4.39 for the H100 and $9.29 for the B300). Your Pod bill also
depends on setup time, downloads, batch retries and storage. We reloaded
both adapters on GPU and verified all 200 tensors in each.

### Why did the H100 make four times as many updates?

Transformers tried the eight longest pairs first. The B300 fit all eight.
The H100 ran out of memory and retried with smaller batches until two fit.

The trainer combines four passes per update. That works out to eight pairs
per update on the H100 and 32 on the B300. Both GPUs saw all 128 pairs,
so the H100 made 16 updates and the B300 made four.

**If you run out of memory after an update**, the script stops. Lower
`per_device_train_batch_size` in `ORPOConfig` and restart from the base
model in a fresh directory.

## What does the script train?

Each pair contains a prompt, a preferred answer and a rejected answer.
Odds Ratio Preference Optimization (ORPO) trains Qwen4 to favor the
preferred answer. Only the rank-16 LoRA adapter on the attention layers
changes. The base weights stay frozen.

The script makes one pass through 102 pairs from
[ORPO-DPO-Mix](https://huggingface.co/datasets/mlabonne/orpo-dpo-mix-40k)
and 26 from [Anthropic helpful-base](https://huggingface.co/datasets/Anthropic/hh-rlhf).
It pins the datasets, model weights and [Qwen tokenizer code](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).

## When did the B300 cost less?

For a fair speed comparison, we ran a **separate 1,000-pair benchmark**
with the same examples and update count on both GPUs. At one pair per
pass, the H100 cost less. Tuning reversed the result.

The B300 kept intermediate results in memory and processed five pairs
per pass. The H100 recomputed those results to save memory and processed
two. Both made 50 updates of 20 pairs.

We excluded the first update because the H100 started fresh and the B300
reused a container. Over the remaining 694,949 tokens, the B300 delivered
**3.15× the throughput at 33% lower estimated GPU cost** ($0.53 versus
$0.79). Neither tuned run clearly reduced loss on 100 held-out prompts.

[Reproduce the comparison and see the full results](https://github.com/daniel-furman/sft-demos/tree/da0d28809b72a4cd9d77fd3bbb17695df31587e1/_perf/qwen-orpo-benchmark).

## Coming soon · A 10,000-pair adapter

We’ll share a separate Qwen4 LoRA adapter trained on one B300 with
conversations up to 4,096 tokens per branch. The Hugging Face model card
will include loading instructions, measured training cost, evaluation
results and three unedited replies.

[Daniel Furman](https://github.com/daniel-furman) · RunPod provided compute credits.
