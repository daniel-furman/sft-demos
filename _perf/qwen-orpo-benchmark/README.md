# Qwen4 ORPO on RunPod

This benchmark compares NVIDIA’s B300 and H100 SXM on the same 1,000
preference pairs. Both GPUs fine-tuned [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
using Odds Ratio Preference Optimization (ORPO).

Over updates 2–50, the B300 delivered **2.52× the throughput at 16% lower estimated GPU cost per token**
than the H100 SXM. [See the full training times](#training-cost-in-fresh-containers).

[Run the three-file example](examples/) to reproduce the timing comparison.
To [train and evaluate adapters](#train-on-1000-pairs-with-tuned-batches), [set up a Pod](#set-up-the-pod)
with **180 GB of container disk**.

## What fits on one GPU?

| Test | H100 SXM 80 GB | B300 288 GB |
|---|---:|---:|
| 3,759-token branch, one update | Out of memory | 82.16 GiB |
| 8,516-token branch, one update | Out of memory | 116.26 GiB |
| Largest tested batch, up to 1,024 tokens per branch | 2 pairs | 22 pairs |

A branch consists of the prompt and one answer. The first two rows show
peak PyTorch memory during one update on each long pair from ORPO-DPO-Mix.

The last row shows the largest batches tested successfully on the
mixed training sample. The [standalone example](examples/) uses two pairs
per pass on the H100 and five on the B300. See [how the batch sizes were chosen](#choosing-the-batch-sizes).

## Training cost in fresh containers

Each GPU ran [`examples/train.py`](examples/train.py) once in a fresh
container. Both processed the same 1,000 pairs in the same order and made
50 updates of 20 pairs. The H100 recomputed activations and processed two
pairs per pass. The B300 kept activations in memory and processed five.

The rank-16 LoRA adapters added 11.3 million trainable parameters to the
attention layers. Both GPUs used BF16 compute and kept the FP8 experts frozen.

| Updates 2–50 | H100 SXM | B300 |
|---|---:|---:|
| Hourly GPU rate | $4.39 | $9.29 |
| Training time | 703.29 s | 279.40 s |
| Tokens/s | 988 | 2,487 |
| Est. GPU cost | $0.86 | $0.72 |

The table covers 694,949 tokens. It excludes the first optimizer update
to reduce the effect of initialization and kernel compilation.

Including the first update, training took 877.20 seconds on the H100 and 476.33 seconds on the B300.
Across all 50 updates, the B300 delivered **1.84× the throughput** of the H100.

The full Pod sessions also included setup, downloads and export.
The H100 session lasted 1,404 seconds (estimated $1.71).
The B300 session lasted 808 seconds (estimated $2.09).
Both estimates exclude storage.

Both runs completed 50 finite updates. All 200 adapter tensors matched
after reloading on each GPU. A single run per GPU can’t show run-to-run variation.

**Timing check.** The H100 took about 108 seconds on update six. The logs
don’t separate compilation from computation. For updates 21–50, the logs
show about 347 seconds on the H100 and 137 on the B300 (2.53× throughput).

## Did the adapter improve?

Separate runs measured quality on 100 held-out prompts. Each row compares
an adapter with its base model on the same GPU.

- **Fixed** runs processed one pair per pass and made 250 updates of four pairs each.
- **Tuned** runs used the [example settings](#train-on-1000-pairs-with-tuned-batches)
  and made 50 updates of 20 pairs each.

Both fixed runs reduced ORPO loss without changing preference accuracy.
Neither tuned run showed a clear change in loss. Both settings used a peak
learning rate of `2e-6`. The number of updates also changed, so the
comparison can’t isolate the effect of batch size.

| Run | ORPO loss before → after | Loss change [95% CI] | Accuracy before → after | Change [95% CI] |
|---|---:|---:|---:|---:|
| Fixed H100 | 2.604 → 2.503 | −0.101 [−0.116, −0.087] | 68% → 68% | 0 pp [−3, +3] |
| Fixed B300 | 2.597 → 2.508 | −0.090 [−0.105, −0.076] | 66% → 66% | 0 pp [−4, +4] |
| Tuned H100 | 2.604 → 2.601 | −0.003 [−0.011, +0.004] | 68% → 67% | −1 pp [−3, 0] |
| Tuned B300 | 2.597 → 2.603 | +0.006 [−0.004, +0.014] | 66% → 67% | +1 pp [−2, +5] |

Preference accuracy measures how often the model ranked the chosen answer
above the rejected one. Changes are in percentage points (pp).
The paired 95% confidence intervals reflect variation across prompts.
They come from 10,000 bootstrap samples of the same 100 prompts.

The [history experiment](#does-earlier-dialogue-help) tested whether keeping earlier turns helped.

## Set up the Pod

[Deploy RunPod’s PyTorch template](https://console.runpod.io/deploy?template=vm936006d3)
on one H100 SXM or B300 with a driver that supports CUDA 13.2.
Set the **container disk to 180 GB** before deployment. The weights won’t
fit on the default 50 GB disk. Keep the default 30 GB volume.
You don’t need a separate network volume.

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

Run the remaining commands from `_perf/qwen-orpo-benchmark/`.
Python loads [the benchmark package](qwen_orpo/) directly from that directory.
The [CPU tests](tests/) use the same pinned tokenizer and input data.
For the tuned 1,000-pair run without evaluation, use the [three-file example](examples/).

## Verify one training step

Run a smoke test with one pair from each dataset. Add `--output` to
save the adapter and metrics in a new directory.

```bash
.venv/bin/python -u -m qwen_orpo.smoke
# Or save the same test
.venv/bin/python -u -m qwen_orpo.smoke --output adapters/h100-smoke
```

Look for a finite `loss` and a positive `max_update`. The script checks that
Trainer preserved the token IDs and masks. It also verifies that training
changed the first LoRA B matrix. To test the memory limit, it truncates
both branches of ORPO-DPO-Mix row 18,928 to 1,024 tokens.

## Run the short benchmark

Run the same command on each Pod. Change `h100` to `b300` for the second
output directory. Copy both directories to your computer before terminating
the Pods.

```bash
.venv/bin/python -u -m qwen_orpo.benchmark micro --output adapters/h100
```

Each optimizer step accumulates four pairs, one at a time. The run uses
rank-16 attention LoRA with BF16 compute and FP8 base weights. The optimizer is
PyTorch AdamW. The learning rate rises to 2e-6 over 10 steps and then decays linearly.

The timer starts after step 5 and stops after step 25. Both boundaries
synchronize CUDA. For the 80 timed pairs, the token count includes each
prompt twice (once per answer) and excludes padding.
Check that `config.pair_ids` matches in both metrics files before comparing
throughput. The script samples GPU power and utilization at the end of each
timed step. Those snapshots can’t tell you total energy use.

## Train on 1,000 pairs with a fixed batch

```bash
.venv/bin/python -u -m qwen_orpo.benchmark full --output adapters/qwen4-orpo
```

The sampler sets aside 80 ORPO and 20 Anthropic prompts for evaluation.
Training runs for one epoch on 800 ORPO and 200 Anthropic pairs
(250 optimizer steps). The timer excludes evaluation and export.

Read `metrics.json` for overall and per-source [quality metrics](#did-the-adapter-improve)
including loss, preference accuracy and reward margin. The manifest records
source row IDs, normalized prompt hashes and exclusion counts.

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
A speed test on 64 pairs of varying lengths used a zero learning rate.
The H100 processed 1.49 pairs/s at batch 2. The B300 processed 2.60 pairs/s
at batch 22. Choosing 20 pairs per update divides the 1,000 pairs into
exactly 50 updates.

A second test compared two B300 settings. On 80 pairs
sorted by length, the B300 processed 4.05 pairs/s at batch 5 without checkpointing
and 3.16 at batch 20 with checkpointing. Batch 10 without checkpointing ran
out of memory. Transformers kept the selected batch sizes for four trial
updates on each GPU.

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

The adapter reduced perplexity on all three external samples. It assigned
higher probability to the reference answers.

| Sample | Base perplexity | 10K adapter | Change [95% CI] |
|---|---:|---:|---:|
| CoQA, 100 stories | 2.287 | 1.993 | −0.294 [−0.683, −0.053] |
| UltraChat, 50 short conversations | 2.566 | 2.268 | −0.298 [−0.377, −0.234] |
| UltraChat, 50 long conversations | 2.727 | 2.446 | −0.281 [−0.354, −0.221] |

The 10,000-pair run used more data and a longer context window. These
scores can’t separate the effects of those changes.

## Does earlier dialogue help?

Training with earlier turns showed **no clear gain**. On 100 CoQA
stories, the estimated effect was −0.106 nats per answer token. The bootstrap
standard error was 0.110 and the 95% CI ranged from −0.329 to +0.104.

Given the full dialogue, the full-history adapter had higher mean loss
than the last-turn adapter (+0.026 nats/token) and the base model
(+0.003). Without earlier turns, the gap between adapters
widened to +0.132. Subtracting that gap from +0.026 gives −0.106.

The confidence interval crossed zero. Neither loss comparison favored
the full-history adapter.

The unrelated-history control passed. The full-history adapter scored the
original dialogue better than unrelated dialogue (−2.656 nats/token,
95% CI −3.288 to −2.052). The model used earlier turns at evaluation time.
Whether training improved that ability remains uncertain.

Run both commands on the same GPU type. Each trains for 125 updates.

```bash
.venv/bin/python -u -m qwen_orpo.benchmark full --history full --output adapters/history-full
.venv/bin/python -u -m qwen_orpo.benchmark full --history last --output adapters/history-last
```

Both runs use the same 500 multi-turn pairs in the same order. The sampler
shuffles each split with seed 42 and selects without replacement. It
deliberately favors long conversations.

- ORPO-DPO-Mix contributes 300 prompts over 1,024 tokens and 100 shorter prompts.
- [Anthropic HH-RLHF helpful-base](https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa/helpful-base)
  contributes 100 shorter prompts. Anthropic IDs start at 44,245.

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
The story and final question stay the same across three versions of each
prompt. One keeps the original dialogue. Another omits earlier turns.
The third substitutes dialogue of similar length from another story.

The evaluator excludes stories and final questions that exactly match
a normalized user turn in either training source.

For each adapter, subtract the last-turn NLL per answer token from the
full-history NLL per answer token. Then subtract the last-turn adapter’s
difference from the full-history adapter’s difference. Negative values
favor training with history.

The evaluator sets `passes_checks` in `comparison.json` to true only when
all four conditions hold.

- The paired 95% interval for the training effect falls below zero.
- With the full dialogue, the full-history adapter matches or beats the base model on NLL.
- It also matches or beats the last-turn adapter on NLL.
- The original dialogue yields lower loss than unrelated history, with a 95% interval below zero.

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

[Rent a B300 or H100 on RunPod](https://get.runpod.io/daniel-b300-dec2026).
If you sign up through this referral link, I earn a commission on your usage.
