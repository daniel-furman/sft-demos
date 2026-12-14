# Qwen4 ORPO on RunPod

In the original 1,000-pair benchmark, the tuned B300 delivered
**3.15× the throughput at 33% lower estimated GPU cost** than the H100 SXM
over updates 2–50. The B300 processed 3,361 tokens/s versus 1,067 on
the H100 ($0.53 versus $0.79 for the same 694,949 tokens).

In the [standalone rerun](examples/#how-did-the-standalone-script-compare)
with fresh containers, the B300 delivered 2.52× the throughput at 16% lower
estimated GPU cost over updates 2–50. Including the first update, the H100
cost less ($1.07 versus $1.23).

[Deploy on RunPod](https://console.runpod.io/deploy?template=vm936006d3) with
**180 GB of container disk** · [Run the tuned 1,000-pair example](examples/)

The benchmark fine-tuned [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
on 1,000 preference pairs with Odds Ratio Preference Optimization (ORPO).
The rank-16 LoRA adapters added 11.3 million trainable parameters to
the attention layers. The FP8 experts stayed frozen. Both GPUs used BF16 compute.

[Set up a Pod](#set-up-the-pod) · [Repeat the tuned runs](#train-on-1000-pairs-with-tuned-batches) · [Check model quality](#did-the-adapter-improve)

## What fits on one GPU?

| Test | H100 SXM 80 GB | B300 288 GB |
|---|---:|---:|
| 3,759-token branch, one update | Out of memory | 82.16 GiB |
| 8,516-token branch, one update | Out of memory | 116.26 GiB |
| Largest tested batch, up to 1,024 tokens per branch | 2 pairs | 22 pairs |

A branch includes the prompt and one answer. Peak memory covers the
PyTorch allocations during one update. The two long pairs
come from ORPO-DPO-Mix. The batch probe uses the mixed training sample.
The [standalone example](examples/) uses the tuned batches of two and five
pairs. These limits apply to this recipe.

## Sustained throughput and cost

Timing starts after the first update. That update took 81.40 seconds on
a restarted H100 Pod and 14.13 seconds on a B300 that reused the container
from the fixed run and batch probes. Neither run timed compilation separately.

| Setting | GPU | Tokens after update 1 | Seconds | Tokens/s | Est. GPU cost |
|---|---|---:|---:|---:|---:|
| Tuned | H100 SXM | 694,949 | 651.12 | 1,067 | $0.79 |
| Tuned | B300 | 694,949 | 206.78 | 3,361 | $0.53 |
| Fixed | H100 SXM | 705,134 | 984.89 | 716 | $1.20 |
| Fixed | B300 | 705,134 | 731.95 | 963 | $1.89 |

At $9.29/hour for the B300 and $4.39/hour for the H100, the B300 needs
2.12× the throughput to match the H100’s training cost. Ratios use
unrounded measurements. One run per GPU per setting leaves run-to-run
variation unknown.

The tuned B300 kept activations in memory and processed five pairs per
pass. The H100 recomputed activations and processed two. Both grouped
similar lengths and made 50 updates of 20 pairs each. Fixed runs made
250 updates of four pairs in shuffled order, one pair per pass, with
checkpointing on both cards.

At one pair per pass, the H100 cost less ($1.20 versus $1.89 over updates 2–250).

## One full epoch and Pod costs

Both GPUs processed 707,841 tokens per run. Pair order matched within
each comparison. All 200 adapter tensors matched after each reload.
Including the unequal first updates gives 3.32× throughput and 36% lower
estimated cost on the tuned B300.

| Setting | GPU | Training seconds | Tokens/s | Est. GPU cost | Peak GiB |
|---|---|---:|---:|---:|---:|
| Tuned | H100 SXM | 732.52 | 966 | $0.89 | 71.91 |
| Tuned | B300 | 220.91 | 3,204 | $0.57 | 237.39 |
| Fixed | H100 SXM | 1,057.62 | 669 | $1.29 | 62.64 |
| Fixed | B300 | 794.66 | 891 | $2.05 | 62.64 |

Training time covers `trainer.train()`. Pod sessions also include setup,
evaluation and export. GPU cost estimates use the observed hourly
rates and exclude storage.

| Pod session | Seconds | Est. GPU cost |
|---|---:|---:|
| H100 SXM, fixed | 1,783 | $2.17 |
| H100 SXM, tuned | 1,479 | $1.80 |
| H100 SXM, failed startup | 177 | $0.22 |
| B300, both runs, batch probes and both history experiments | 3,888 | $10.03 |
| B300, separate evaluation of the base and six adapters | 909 | $2.35 |

The shared B300 session covered several experiments. Use the training
windows above to compare the cost of the same work on each GPU.

## Short benchmark · 80 timed pairs

The B300 processed 35.9% more tokens per second in one matched run.
The H100 cost less for the same 80 timed pairs. Both runs used 64 ORPO
and 16 Anthropic pairs in the timed window, totaling 65,244 tokens.

| GPU | Seconds | Tokens/s | Peak GiB | Timed GPU estimate |
|---|---:|---:|---:|---:|
| H100 SXM | 80.92 | 806 | 62.68 | $0.099 |
| B300 | 59.57 | 1,095 | 62.68 | $0.154 |

Both GPUs completed 25 steps on the same 100 pairs in the same order.
All 200 adapter tensors matched after reload. Timing excludes setup
and the first five steps.

## Did the adapter improve?

Both fixed runs reduced ORPO loss on 100 held-out prompts. Preference
accuracy stayed flat. Neither tuned run showed a clear loss change.
Both settings used a peak learning rate of `2e-6`. The tuned runs made
50 updates instead of 250, so these runs cannot isolate the effect of batch size.

Each row compares the adapter with the base model on the same GPU.

| Run | ORPO loss before → after | Loss change [95% CI] | Accuracy before → after | Change [95% CI] |
|---|---:|---:|---:|---:|
| Fixed H100 | 2.604 → 2.503 | −0.101 [−0.116, −0.087] | 68% → 68% | 0 pp [−3, +3] |
| Fixed B300 | 2.597 → 2.508 | −0.090 [−0.105, −0.076] | 66% → 66% | 0 pp [−4, +4] |
| Tuned H100 | 2.604 → 2.601 | −0.003 [−0.011, +0.004] | 68% → 67% | −1 pp [−3, 0] |
| Tuned B300 | 2.597 → 2.603 | +0.006 [−0.004, +0.014] | 66% → 67% | +1 pp [−2, +5] |

Preference accuracy measures how often the model ranked the chosen
answer above the rejected one. Accuracy changes use percentage
points (pp). The paired 95% confidence intervals come from 10,000
bootstrap samples of the same 100 prompts. These capture variation
across prompts. The [history experiment](#does-earlier-dialogue-help)
tests whether preserving earlier turns helped.

## Set up the Pod

[Deploy RunPod’s PyTorch template](https://console.runpod.io/deploy?template=vm936006d3).
Choose one H100 SXM or B300 and a driver that supports CUDA 13.2.
**Increase the container disk to 180 GB** before deploying. The default
50 GB cannot hold the weights. The default 30 GB volume is sufficient.
No separate network volume is necessary.

The test Pods used `runpod/pytorch:3.1.0-cu1320-torch2150-ubuntu2404` and driver
595.112.07. Run the following commands from the repository root on the
container disk. Keep Hugging Face and W&B credentials off the Pod.
The first run downloads about 60 GB of public weights and executes
[Qwen’s pinned tokenizer code](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenization_qwen4.py).

```bash
cd _perf/qwen-orpo-benchmark
uv venv --python 3.12
uv pip install -r requirements.txt
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

Run the commands below from `_perf/qwen-orpo-benchmark/`. Python loads
[the benchmark package](qwen_orpo/) directly from this directory.
The [three-file example](examples/) runs the tuned 1,000-pair training
without the evaluation suite. The
[CPU tests](tests/) use the same pinned tokenizer and input data.

## Verify one training step

Run a smoke test with one pair from each dataset. Add `--output` to
save the adapter and metrics in a new directory.

```bash
.venv/bin/python -u -m qwen_orpo.smoke
# Or save the same test
.venv/bin/python -u -m qwen_orpo.smoke --output adapters/h100-smoke
```

Look for a finite `loss` and a positive `max_update`. The script checks
that Trainer preserved the token IDs and masks and that the first LoRA
B matrix changed. This test truncates both branches of ORPO-DPO-Mix
row 18,928 to 1,024 tokens to exercise the memory limit.

## Run the short benchmark

Run the same command on each Pod. Change `h100` to `b300` for the second
output directory. Copy both directories to your computer before terminating
the Pods.

```bash
.venv/bin/python -u -m qwen_orpo.benchmark micro --output adapters/h100
```

Each optimizer step accumulates four pairs, one at a time. The run uses rank-16
attention LoRA, BF16 compute, FP8 base weights and PyTorch AdamW. The
learning rate warms up for 10 steps to 2e-6, then decays linearly.

The timer starts after step 5 and stops after step 25. Both boundaries
synchronize CUDA. Compare `config.pair_ids` in both metrics files before
comparing throughput. The 80 timed pairs count the shared prompt twice,
once per answer, and exclude padding. The script samples GPU power and
utilization at each timed step’s end. These snapshots do not measure total energy.

## Train on 1,000 pairs with a fixed batch

```bash
.venv/bin/python -u -m qwen_orpo.benchmark full --output adapters/qwen4-orpo
```

This preset trains on 800 ORPO and 200 Anthropic pairs for one epoch
(250 optimizer steps). The sampler reserves 80 ORPO and 20
Anthropic prompts before sampling. Read `metrics.json` for overall and
per-source loss, preference accuracy and reward margin. The training
timer excludes evaluation and export. The manifest records source row
IDs, normalized prompt hashes and exclusion counts.

## Train on 1,000 pairs with tuned batches

Run the command for your GPU. The sampler groups similar lengths into updates
of 20 pairs, then shuffles the updates with seed 42. Each chosen sequence
contributes its mean token loss, so longer answers carry the same weight
at either batch size. The learning rate warms up over 4% of the updates.

```bash
# H100 SXM
.venv/bin/python -u -m qwen_orpo.benchmark full --group-by-length --pairs-per-step 20 \
  --microbatch 2 --output adapters/h100-tuned

# B300
.venv/bin/python -u -m qwen_orpo.benchmark full --group-by-length --pairs-per-step 20 \
  --microbatch 5 --no-activation-checkpointing --output adapters/b300-tuned
```

### Choosing the batch sizes

The longest batches fit two pairs on the H100 and 22 on the B300.
The speed test used 64 pairs of varying lengths and a zero learning rate.
The H100 processed 1.49 pairs/s at batch 2 and the B300 processed 2.60
at batch 22. At 20 pairs per update, 1,000 pairs give exactly 50 updates.

On a separate sample of 80 length-sorted pairs, the B300 processed 4.05
pairs/s at batch 5 without checkpointing versus 3.16 at batch 20 with it.
Batch 10 without checkpointing ran out of memory. Transformers held the
selected sizes for four trial updates on each card.

```bash
# Test capacity on either GPU
.venv/bin/python -u -m qwen_orpo.capacity

# Verify the H100 batch with ten forward passes per update
.venv/bin/python -u -m qwen_orpo.capacity --start 2 --accumulation 10

# Compare B300 settings and verify the selected batch
.venv/bin/python -u -m qwen_orpo.capacity --sizes 20
.venv/bin/python -u -m qwen_orpo.capacity --no-activation-checkpointing --sizes 2 4 5 10
.venv/bin/python -u -m qwen_orpo.capacity --no-activation-checkpointing --start 5 --accumulation 4
```

## Train on longer conversations

```bash
.venv/bin/python -u -m qwen_orpo.capacity --pair 492
.venv/bin/python -u -m qwen_orpo.capacity --pair 511
.venv/bin/python -u -m qwen_orpo.benchmark full --featured \
  --group-by-length --microbatch 2 --pairs-per-step 4 --output adapters/featured
```

The first two commands each train on one intact pair. The longer branches
contain 3,759 and 8,516 tokens respectively. Other attention or memory
settings could change what fits.

### Featured 10,000-pair adapter

[Download the LoRA adapter](https://huggingface.co/dfurman/Qwen4-35B-A3B-FP8-ORPO-10K).
Training took 6,611.16 seconds on one B300 and cost an estimated $17.06.
The full training Pod session cost an estimated $18.97, including setup,
holdout evaluation and export. Both estimates exclude storage.

Each training sequence included the conversation and one answer, up to
4,096 tokens total. The 100 held-out prompts used the same 1,024-token
limit as the benchmark, including one answer. ORPO loss fell from 2.597
to 1.284. Preference accuracy stayed at 66%.

The [model card](https://huggingface.co/dfurman/Qwen4-35B-A3B-FP8-ORPO-10K#three-sample-replies) shows
three prompts, each sampled five times at high reasoning effort. Expand
each example to see Qwen’s reasoning alongside the selected reply.

The adapter assigned higher probability to the reference answers on all
three external samples, lowering perplexity.

| Sample | Base perplexity | 10K adapter | Change [95% CI] |
|---|---:|---:|---:|
| CoQA, 100 stories | 2.287 | 1.993 | −0.294 [−0.683, −0.053] |
| UltraChat, 50 short conversations | 2.566 | 2.268 | −0.298 [−0.377, −0.234] |
| UltraChat, 50 long conversations | 2.727 | 2.446 | −0.281 [−0.354, −0.221] |

Both the amount of training data and the context limit changed. These
scores cannot tell us which change helped.

## Does earlier dialogue help?

Training with earlier turns showed **no clear gain**. On 100 CoQA
stories, the estimated effect was −0.106 nats per answer token (bootstrap
SE 0.110, 95% CI −0.329 to +0.104). The interval includes zero.

With the full dialogue, the full-history adapter had higher mean loss
than both the last-turn adapter (+0.026 nats/token) and the base model
(+0.003). Without earlier turns, the gap between adapters widened to
+0.132. Subtracting that gap from +0.026 gives −0.106.

The result failed two checks. The interval crossed zero, and full-context
loss exceeded both comparison values. The unrelated-history control
passed. The full-history adapter scored the original dialogue better
than unrelated dialogue (−2.656 nats/token, 95% CI −3.288 to −2.052).
That shows the model used the dialogue at evaluation time. Whether
training improved that ability remains uncertain.

Run both commands on the same GPU type. Each trains for 125 updates.

```bash
.venv/bin/python -u -m qwen_orpo.benchmark full --history full --output adapters/history-full
.venv/bin/python -u -m qwen_orpo.benchmark full --history last --output adapters/history-last
```

Both runs use the same 500 multi-turn pairs in the same order. The
sampler shuffles each split (seed 42) and selects without replacement.
The sample includes 300
prompts over 1,024 tokens and 100 shorter prompts from ORPO-DPO-Mix,
plus 100 shorter prompts from [Anthropic HH-RLHF helpful-base](https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa/helpful-base).
IDs for Anthropic start at 44,245. The sample deliberately favors long conversations.

`full` keeps the conversation. `last` keeps the final user message.
Both score the same final answers and end-of-turn tokens. Only this
experiment limits the chosen negative log likelihood (NLL) to the answer.
The two runs process different token counts and fall outside the
throughput comparison.

## Score answers on separate test sets

One B300 scored every adapter on the same reference answers with the
original dialogue. Lower perplexity indicates higher probability for
the reference text. The GPU names identify where each adapter trained.

| Adapter | CoQA (100) | UltraChat short (50) | UltraChat long (50) |
|---|---:|---:|---:|
| Base model | 2.287 | 2.566 | 2.727 |
| Fixed H100 | 2.280 | 2.536 | 2.703 |
| Fixed B300 | 2.230 | 2.531 | 2.701 |
| Tuned H100 | 2.364 | 2.555 | 2.728 |
| Tuned B300 | 2.312 | 2.563 | 2.724 |
| Full history | 2.274 | 2.549 | 2.717 |
| Last turn | 2.242 | 2.550 | 2.717 |

On CoQA, base perplexity rose from 2.29 with the original dialogue to
13.85 with unrelated dialogue and 136.79 with the final question alone.
The story stayed visible in all three conditions.

UltraChat showed the same pattern as the held-out ORPO loss. Both
fixed adapters reduced perplexity on both splits. The paired 95%
intervals excluded zero for all four changes. All four intervals for
the tuned adapters included zero.

| Change from base [95% CI] | UltraChat short | UltraChat long |
|---|---:|---:|
| Fixed H100 | −0.031 [−0.045, −0.017] | −0.024 [−0.037, −0.013] |
| Fixed B300 | −0.036 [−0.051, −0.023] | −0.026 [−0.040, −0.016] |
| Tuned H100 | −0.011 [−0.031, +0.005] | +0.001 [−0.011, +0.012] |
| Tuned B300 | −0.004 [−0.021, +0.011] | −0.004 [−0.014, +0.007] |

Perplexity weights answers by length. The primary history comparison
gives each story equal weight.

```bash
.venv/bin/python -u -m qwen_orpo.evaluate --adapter adapters/qwen4-orpo adapters/featured --output results/qwen
.venv/bin/python -u -m qwen_orpo.evaluate --history-arms adapters/history-full adapters/history-last --output results/history
```

Use `--adapter` and `--history-arms` together to score the base once.
Give each adapter directory a distinct name.

The primary history test uses 100 [CoQA validation stories](https://huggingface.co/datasets/stanfordnlp/coqa).
Each prompt keeps the story and final question fixed. Only the earlier
dialogue changes. It contains the original turns, no prior turns or turns
from another story of similar dialogue length. The evaluator excludes stories and final
questions that exactly match a normalized user turn in either training source.

For each adapter, subtract last-turn NLL from full-history NLL per answer
token. Then subtract the last-turn adapter’s difference from the full-history
adapter’s difference. Negative values favor training with history.
The checks in `comparison.json` require the paired 95% interval to fall
below zero, full-context NLL to match or beat both the base and the other
adapter, and the original dialogue to beat unrelated history with a 95%
interval below zero.

For a secondary check, the evaluator shuffles [UltraChat test_sft](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
with seed 42. It excludes normalized user turns found in either training source
and keeps 50 short conversations and 50 with prompts over 1,024 tokens.
Qwen defines both groups. Prior exposure during model training is unknown.

Scoring uses the same three history conditions and excludes template tokens. Compare
[perplexity within a tokenizer](https://huggingface.co/docs/transformers/perplexity)
and bits per UTF-8 byte across tokenizers. Each score row stores summed
negative log likelihood, answer tokens and bytes. The JSON reports paired
changes, one bootstrap standard error and a 95% percentile interval from
10,000 prompt resamples with seed 42. These intervals measure prompt
variation only. Training set size and context limit both change in the
featured run, so a gain cannot isolate the effect of either change.

## Verify the chat template on CPU

```bash
.venv/bin/python -m unittest discover -s tests
```

Run `.venv/bin/python -m qwen_orpo.audit --output results/audit` to check every
preset and save its sample manifest. The sampler shuffles [ORPO-DPO-Mix](https://huggingface.co/datasets/mlabonne/orpo-dpo-mix-40k/tree/0f72511202b8f093e9be60e1683d84b046062e36)
and Anthropic helpful-base with seed 42 and deduplicates normalized prompts
across both sources. Short presets allow 512 prompt tokens and 1,024 per
branch. The featured preset includes 8,000 ORPO and 2,000 Anthropic pairs,
prioritizing long multi-turn prompts without replacement.

The test compares all 2,200 training and holdout sequences after TRL batching with Qwen’s
`apply_chat_template(tokenize=True, enable_thinking=False)`. Both answers
share the same prompt through the assistant’s empty thinking block. Each
ends in `<|im_end|>` and a newline, token IDs `[248046, 198]`.

For the preference term, the test checks [Qwen’s training flags](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py#L432-L453)
on the final turn. Only the answer and turn terminator count.
[TRL’s separate chosen-sequence loss](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/orpo/orpo_trainer.py#L791-L804)
includes the whole unpadded sequence. The one-step smoke test deliberately
truncates a longer pair to exercise the memory limit.

## Reload your local adapter

The example below loads the adapter from the `full` command.
Run it from the benchmark directory after training exits. If you chose a
different output directory, change `adapter_dir` to match.

```python
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import Qwen4MoeForConditionalGeneration

adapter_dir = Path("adapters/qwen4-orpo").resolve(strict=True)
config = PeftConfig.from_pretrained(str(adapter_dir), local_files_only=True)

base = Qwen4MoeForConditionalGeneration.from_pretrained(
    config.base_model_name_or_path, revision=config.revision, token=False,
    dtype=torch.bfloat16, device_map={"": 0}, experts_implementation="grouped_mm",
    attn_implementation="eager",
)
model = PeftModel.from_pretrained(
    base, str(adapter_dir), adapter_name=adapter_dir.name, local_files_only=True,
).eval()
print(model.active_adapters)  # ['qwen4-orpo']
```

Check that the printed name matches your adapter directory. Copy
`adapter_model.safetensors`, `adapter_config.json` and `metrics.json` to
your computer before stopping the Pod. The scripts make no uploads.

## Why eager attention?

On one B300, the cuDNN backend for scaled dot-product attention returned
nonfinite query gradients on the first pair. The key and value gradients
were finite. Replacing the expert backward multiplication with a reference
implementation still failed. Both GPUs use eager attention. The trainer stops
before the optimizer update if the gradient norm is nonfinite.

RunPod provided compute credits. Daniel Furman adapted the
[Qwen2-72B demo](../../_peft/qwen-2/%5B24_07_03%5Dtrain_qwen_2_72b_orpo.py).
