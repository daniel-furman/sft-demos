# Qwen4 ORPO on RunPod · December 13, 2026

I adapted my [Qwen2-72B ORPO example](https://github.com/daniel-furman/sft-demos/blob/main/_peft/qwen-2/%5B24_07_03%5Dtrain_qwen_2_72b_orpo.py) for Qwen4 and ran a fresh H100 SXM baseline against one B300. To control for container reuse, each GPU ran the same standalone script once in a fresh container. Over updates 2–50, the B300 delivered **2.52× the throughput at 16% lower estimated GPU cost**. The H100 cost less for all 50 updates ($1.07 versus $1.23).

[Benchmark and results](../../../../README.md) · [Three-file example](../../../../examples/) · [Deploy on RunPod](https://console.runpod.io/deploy?template=vm936006d3) · [PR #33](https://github.com/daniel-furman/sft-demos/pull/33)

Daniel Furman ([@daniel-furman](https://github.com/daniel-furman)) · RunPod provided compute credits.

## Goals

### What fits on one GPU?

At one pair per pass, the B300 completed an update on each intact test pair. The multi-turn pair peaked at 82.16 GiB for a 3,759-token branch. The longest pair peaked at 116.26 GiB for an 8,516-token branch. The H100 ran out of memory on both with this recipe.

For branches up to 1,024 tokens, the largest batches we tested successfully were 22 pairs on the B300 and two on the H100. The standalone example uses the tuned settings below. It trains on the same 1,000 pairs in the same order on both GPUs.

### When does the B300 cost less?

At the observed hourly rates, the B300 needed 2.12× the H100’s throughput to break even. We tested each setting once per GPU using the same model revision. Within each comparison, we matched pair order, per-pair loss weighting, pairs per update and update count.

| Run | Pairs per pass (H100 / B300) | Pairs per update | Workload |
|---|---:|---:|---|
| Short baseline (`micro`) | 1 / 1 | 4 | 5 warmup updates, then 80 timed pairs |
| Fixed (`full`) | 1 / 1 | 4 | 1,000 pairs, 250 updates |
| Tuned (`full`) | 2 / 5 | 20 | 1,000 pairs, 50 updates |

We chose batches for speed. Both fixed runs used activation checkpointing. In the tuned runs, the H100 recomputed activations while the B300 kept them in memory.

The reported timings and Pod costs come from fresh containers. The logs do not measure kernel cache state or compilation time. Separate benchmark runs supply the quality results. The timestamped entries below preserve earlier decisions.

### Did the adapters improve?

Both fixed runs reduced ORPO loss on 100 shared short prompts. Preference accuracy stayed flat. Neither tuned run showed a clear loss change. We report paired 95% bootstrap intervals across prompts.

We also trained two adapters on the same 500 conversations with or without earlier turns. On CoQA, we kept the story and reference answer fixed and compared how much each adapter benefited from seeing the dialogue. We found no clear advantage from training with earlier turns. We also tested unrelated dialogue as a control and scored UltraChat separately. We deferred the optional CalmeRys comparison.

## Restart decision · 16:08 PST

We replaced the original 1,000-pair timings after adding Anthropic HH-RLHF helpful-base to ORPO-DPO-Mix. This reversed the 16:05 decision. The mix covers smoke tests, the standalone example, batch probes, `micro`, both 1,000-pair settings, the history experiment and the 10,000-pair adapter. The two original long pairs remain separate capacity checks. CoQA and UltraChat remain independent evaluations.

The mixed smoke, standalone, short benchmark and capacity checks passed. We stopped and retained all four Pods after those checks. The log below preserves earlier results and decisions as we recorded them.

## Reproducing the 10,000-pair adapter

The featured LoRA uses 10,000 unique prompts with up to 4,096 tokens per branch. We reserve the same 100 short prompts for evaluation. This separate run does not enter the GPU comparison.

Before publishing under `dfurman`, reload the adapter on GPU, verify the Weights & Biases history and export the loss curve to `assets/wandb-loss-10k.png`. Include the decoding settings, prompts and unedited replies in the model card and blog.

### Three sample prompts

Call `model.generate()` directly on the reloaded `PeftModel`. Use `tokenizer.apply_chat_template(..., tokenize=True, add_generation_prompt=True, enable_thinking=False)` and decode only new tokens. Reset `set_seed(42)` for each prompt. Use `max_new_tokens=1000`, `do_sample=True`, `temperature=0.7`, `top_k=50` and `top_p=0.95`.

#### Decimal comparison

**System** You are a helpful assistant that thinks step by step.

**User**

```text
Is the number 9.11 larger than 9.9?
```

#### Table completion

**System** You are a helpful assistant.

**User**

```text
The bakers at the Beverly Hills Bakery baked 200 loaves of bread on Monday morning.
They sold 93 loaves in the morning and 39 loaves in the afternoon.
A grocery store then returned 6 unsold loaves back to the bakery.
How many loaves of bread did the bakery have left?
Respond as succinctly as possible. Format the response as a completion of this table:
|step|subquestion|procedure|result|
|:---|:----------|:--------|:-----:|
```

#### Recipe

**System** You are a helpful assistant.

**User**

```text
What's a good recipe for a spicy margarita?
```

## Release checklist

- Pin model, dataset and package revisions. Test the benchmark and standalone example outside the checkout on a clean install. Use the same example code on both GPUs.
- Link the walkthrough, example, RunPod template and verified adapter from the [repository README](../../../../../../README.md) and draft PR #33.
- Keep the article’s main text to 150–200 words. Separate capacity, throughput and cost, quality and reproduction instructions. Put the three replies and detailed tables below the article.

## Decision log · Pacific time

- 11:54 PST — Compare a short, reproducible training run on each GPU. Report training time and estimated GPU cost separately from total Pod time. Stop idle Pods and delete temporary storage after export.
- 12:17 PST — Use Qwen4-35B-A3B-FP8. The unquantized weights exceed the H100’s 80 GB and the initial 4-bit approach skipped the largest modules.
- 13:08 PST — One H100 SXM trained on a 1,024-token pair with finite loss and a nonzero adapter update. Peak allocation reached 62.56 GiB.
- 13:28 PST — Review code and public writing separately after CLI changes. Refresh the draft PR to match. Pin every documented dependency and log recipe changes when made.
- 13:45 PST — Keep service credentials off the Pod. Save metrics and adapters with `--output` and publish separately.
- 14:05 PST — Repeated the H100 smoke test on a fresh Pod. Verified the adapter files and seven metrics after export. Cold training took 165.96 s. The 582 s session cost about $0.71 in GPU time.
- 14:08 PST — Name each adapter after its run, read the pinned base from `adapter_config.json` and check the active adapter after reload.
- 14:24 PST — Test the full sample through TRL. Smoke row 18928 hid duplicate turn endings, 46 overlong prompts and newline merges at shuffled indices 928 and 1226. Use Qwen’s native tokenization.
- 14:24 PST — Keep the first 1,500 complete pairs through shuffled index 1699 (seed 42). Skip prompts over 512 or branches over 1,024. All 3,000 batched sequences match Qwen IDs and final-turn preference masks. Only the smoke test truncates.
- 14:24 PST — Freeze rank-16 LoRA on self-attention q/k/v/o and linear attention in_proj_qkv/out_proj. Leave gates, shared MLP and experts frozen to preserve the tested footprint. PyTorch AdamW fits the adapter and avoids a bitsandbytes dependency.
- 14:41 PST — Exclude both early B300 runs. The first logged NaNs at step 10. Separate unpadded forwards still produced a nonfinite gradient norm at step 4 despite finite loss. The cause remains unresolved.
- 14:47 PST — The original H100 setup completed 25 steps and reloaded all 200 adapter tensors on GPU. Test a smaller adapter on both cards before comparing. Never mix results from different recipes.
- 15:08 PST — Traced shuffled pair 1447 on B300. Layer 39 cuDNN SDPA backward received a finite output gradient and returned 110,592 nonfinite query entries. Key, value and expert gradients were finite. The failure occurred before clipping or AdamW.
- 15:09 PST — Eager attention passed 25 B300 steps with the original 11,304,960 trainable parameters, grouped experts and checkpointing. Use eager on both cards and reject nonfinite gradient norms before AdamW. The initial timing is a pilot.
- 15:10 PST — Added micro (5 warmup + 20 timed steps), full (1,000 pairs and holdout checks) and the three-file RunPod example. Verified identical tokenization on all 1,500 pairs. CPU rehearsals passed.
- 15:11 PST — Changing only the expert backward matmul to the reference fallback still failed before update 1. Keep eager attention and grouped experts.
- 15:25 PST — Matched micro verified. Identical 100 pair IDs, 59,359 timed tokens, 25 finite steps and 200 tensors reloaded per GPU. H100 SXM 81.65 s, B300 84.71 s for the timed 80 pairs.
- 15:26 PST — Prioritize tuned 1,000-pair wall time and cost. The Qwen2 demo used automatic batch reduction on OOM. That cannot find the fastest size, so test capacity and speed separately. Preserve the fixed runs.
- 15:28 PST — Verified all 25 W&B training steps on each card after local export. Added a capacity probe with optimizer state, long pairs, a CUDA OOM boundary search and a 64-pair speed sample. Probe learning rate is zero. Use fresh weights for measured full runs.
- 15:31 PST — Use Transformers auto_find_batch_size on the longest training pairs, starting one above the measured limit. Record Trainer’s settled size, then restart from clean weights at that fixed size. Keep the three-file example at the default starting size of eight, with automatic reduction.
- 15:35 PST — The B300 fixed-batch example and eager smoke export passed. The simplified standalone example now uses Trainer auto-batching for 128 pairs. CPU retry test passed, GPU verification pending.
- 15:37 PST — B300 fit 22 long pairs per forward pass, 23 ran out of memory. These are probe results. Use the actual Trainer-selected batch for the timed replay.
- 15:37 PST — The first 1,500 seeded pairs include 116 multi-turn conversations. The 512/1,024 limits retain 27. A 4,096-token limit with no prompt cap retains all 116. Test shuffled indices 492 (16 messages, 3,759 tokens) and 511 (8,516 tokens) without truncation.
- 15:38 PST — Fixed B300 full run completed 250 steps over 1,000 pairs in 1,172.56 s. Holdout loss 2.463 → 2.371, preference wins 9 → 10 of 15. Verify GPU reload and exported files before publication.
- 15:49 PST — Fixed 1,000-pair runs verified. Same 783,452 tokens and order. H100 took 1,083.52 s and B300 took 1,172.56 s. Both reloaded all 200 tensors. Original 15-prompt scores are preliminary.
- 15:50 PST — Equalize chosen NLL per pair, require complete updates and use 4% full-run warmup rounded to whole steps. CPU loss and gradients matched across batches of one and four within 1e-5. Probe multiple lengths at zero LR before a clean replay. The standalone example stops on a retry after an update.
- 15:50 PST — Started the separate 10K run. Freeze 100 short holdout prompts and 10,000 paired bootstrap draws (seed 42, one SE and 95% percentile interval). Evaluate answer perplexity within tokenizers and bits per byte across models on a pinned UltraChat sample.
- 16:00 PST — Both batch-one long pairs failed on H100 and passed on B300 (82.16 and 116.26 GiB allocated). This is a capacity result for the pinned eager stack. Trainer passed four variable-length steps at 20 on B300. Started a fresh replay at 20 pairs per update.
- 16:00 PST — Freeze a separate history experiment before scoring. Compare 500 identical multi-turn pairs on B300, 125 updates, one pair per pass, answer-only chosen NLL and unchanged preference masks. Full history retains 346 branches over 1,024 tokens (counted by pair). Last-user prompts fit 512. Both conditions preserve all final target IDs.
- 16:00 PST — Primary endpoint is mean per-conversation answer NLL per token on 100 CoQA validation stories. Keep the story in both prompts. Compare full minus last-turn NLL for the full-history adapter minus the same contrast for the last-turn adapter. Negative favors history. Check absolute full-context NLL and unrelated history to detect degraded controls. Treat UltraChat and preference margins as secondary. Report paired 95% intervals and avoid generalizing across training seeds.
- 16:05 PST — Revised the 500-pair sample before training or scoring. Among unique multi-turn prompts with branches up to 4,096 tokens, 1,309/4,469 ORPO prompts and 5/30,748 additional HH helpful-base prompts exceeded 1,024 tokens. Select 300 long and 100 short ORPO prompts plus 100 short HH prompts without replacement. Verified identical IDs and target tokens in both conditions (1,428,219 vs 426,945 input tokens). Leave the 1K benchmark and 10K adapter unchanged.
- 16:08 PST — Stopped all jobs. Two fresh B300s and the two retained H100s are stopped. Automatic cleanup disabled. Preserve completed logs and adapters as historical controls only.
- 16:08 PST — Proposed restart order is dataset audit, CPU parity tests, smoke and example, capacity probes, both matched comparisons, history arms, 10K and evaluation. Review source quotas and sampling before GPU work. The wider audit found an empty rejected answer. Count exclusions explicitly and fail on unexpected template errors.
- 16:16 PST — Handoff 3 accepted the existing answer-only calculation and withdrew automatic 13-gram filtering. Exact normalized prompts define duplicates. Scanned all 44,245 ORPO and 43,835 HH rows. Both smoke rows and all 128 standalone examples use pinned source IDs. All 11 CPU tests passed, including independent FP32 ORPO loss and gradients and per-source holdout accounting.
- 16:16 PST — Require a Gemini yes/no technical review before resuming compute. Stage 1 proposal covers only smoke and standalone on one H100 and one B300, then stop and retain. Await Daniel’s authorization. Freeze the CoQA story and unrelated-history controls before scoring. Require an absolute full-context gain or tie against both controls and a full-minus-unrelated interval below zero before interpreting a favorable history effect.
- 16:17 PST — CPU audit passed for all eight manifests. Featured sample has 8,000 ORPO and 2,000 HH pairs. 1,368 prompts exceed 1,024 tokens across all turn counts. All eight digests and exclusion totals verified. GPU work remains paused.
- 16:24 PST — Started mixed smoke and standalone checks on one H100 SXM and one B300. The first retained H100 host lacked a free GPU. Keep the second pair stopped.
- 16:27 PST — CPU validation covered 100 CoQA and 100 UltraChat conversations. Both tokenizers preserved each reference answer across full, last and unrelated histories. The CoQA passage stays fixed. No new adapter scores yet.
- 16:37 PST — Approved capacity probes and matched micro after both Stage 1 checks pass. Limit to one H100 and one B300. Stop and retain when finished or blocked. A separate local watchdog checked both active Pods and will stop any of the four project Pods still running at 18:01 PST, ahead of the 18:05 deadline. Longer training remains paused.
- 16:40 PST — Permission to pause if necessary survives handoff. Stop and retain project Pods, verify status and record outstanding work. Both smoke reloads passed. B300 standalone trained 128 pairs at batch 8, verified 200 tensors and stopped. Every H100 retry through batch 2 occurred before the first update.
- 16:45 PST — Stage 1 passed and both Pods stopped. H100 trained 128 pairs at batch 2 after all retries occurred at step zero. B300 used 8. All four adapters reloaded and verified on GPU. Started matched mixed micro before the variable-shape capacity probes to keep cold starts comparable.
- 17:02 PST — Verified both micro exports and identical order, all 25 steps and 65,244 timed tokens. B300 59.57 s (1,095 tokens/s) and H100 80.92 s (806 tokens/s). One run each. H100 cost less for the window. Keep original baseline separate.
- 17:11 PST — Capacity sweep fit 2 on H100 and 22 on B300. Trainer held 2 × 10 and 20 × 1 for four trial updates. Proposed 1K comparison uses 50 updates of 20 pairs. No 1K replay yet. Stage 2 GPU estimate $5.21 excluding disk. All six Stage 1 and 2 exports verified locally. CLI and independent watchdog confirmed all four stopped and retained. Pause for review.
- 18:39 PST — Review 4 cleared matched 1K training. Daniel approved the evening work. Added optional checkpointing and restricted SDPA probes, full-run and post-first-update timing, power samples and CPU timing tests. All 14 local tests passed. Treat projected speedups as hypotheses.
- 18:40 PST — Aim to finish before bed. No planned overnight GPU jobs. Stop and retain all four Pods by 21:50 Pacific. Prioritize verified fixed and tuned 1K comparisons, long-context 10K adapter and both 500-pair history arms. Then score CoQA, UltraChat and shared holdout within the remaining window. Morning deliverables depend on successful exports. Report unfinished work explicitly.
- 18:49 PST — Drafted a download-first model card with separate pinned base, adapter and tokenizer directories. Checked shell syntax, card metadata and offline tokenizer loading. Publication waits for verified 10K weights. Combined adapter and history evaluation can now share a single base pass. All 14 CPU tests passed.
- 18:56 PST — Verified both mixed smoke runs and both 25-step micro histories against W&B. Started a dedicated B300 for the 10K adapter after cancelling spare retries. Keep credentials local and verify the export before publishing.
- 19:00 PST — Isolated handoff packages passed. The standalone archive contains exactly three files and reproduced all 128 rows offline. The benchmark archive passed 14 CPU tests. Lint passed. Preserve the GPU recipes during cleanup.
- 19:02 PST — B300 fixed 1K verified. 707,841 tokens in 794.66 s ($2.05 training). Holdout loss change −0.090 [−0.105, −0.076]. Preference accuracy stayed 66% [−4, +4 pp change]. All 200 tensors matched.
- 19:09 PST — Keep a rolling Neon review record. B300 without checkpointing reached 4.05 pairs/s at batch 5 on the sorted 80-pair probe. Batch 10 OOM. Verify Trainer and the 1K replay before drawing conclusions. Featured 10K entered training.
- 19:11 PST — Both fixed 1K exports passed GPU reload, file hashes and identical pair order. H100 1,057.62 s ($1.29) vs B300 794.66 s ($2.05). B300 1.33× throughput, short of 2.12× cost parity. No accuracy change on either card. Checkpointed B300 batch 20 reached 3.159 pairs/s on 80 sorted pairs.
- 19:14 PST — Both fixed 250-step W&B histories verified. Trainer held B300 batch 5 for four trial updates without checkpointing. Selected 5 × 4 vs H100 2 × 10. First H100 tuned restart stopped before training. Retried after waiting for fresh runtime metadata.
- 19:21 PST — B300 tuned 1K passed export checks. 220.91 s ($0.57), 3,204 tokens/s overall, 3,361 after update one, 237.39 GiB peak. Holdout loss change +0.006 [−0.004, +0.015], accuracy +1 pp [−2, +5]. Both intervals include zero. Await matched H100.
- 19:39 PST — Tuned 1K matched on all 1,000 IDs, 707,841 tokens and 50 updates. H100 732.52 s ($0.89) vs B300 220.91 s ($0.57). B300 3.32× throughput overall, 3.15× after step one and 36% lower estimated training cost. Both loss intervals include zero. H100 stopped.
- 19:47 PST — Neon approved final evaluation. Lead with tuned updates 2–50 (3.15× throughput, 33% lower GPU cost). H100 restarted, B300 reused its container. Separate full training and Pod costs. Both history exports verified on the same 500 IDs. Cancelled the optional SDPA probe during startup.
- 19:52 PST — Applied the writing skill to both README sections, the standalone instructions, CLI, PR, blog and featured card. Rendered six Markdown drafts. Checked local links, anchors, code syntax and the fixed and tuned timing tables against metrics. Both history W&B readbacks passed.
- 20:02 PST — Verified CoQA and UltraChat on the base and six adapters. Recomputed sample IDs, donors, counts, perplexity and 10,000 paired draws. CoQA history effect −0.106 ± 0.110 SE [−0.329, +0.104] nats/token. No clear training advantage. Original dialogue beat unrelated context. Evaluation Pod stopped.
- 20:10 PST — Review 5 cleared the completed benchmark for draft PR #33. Removed the unverified SDPA and CalmeRys options. Validate divisibility against the selected sample. Documented the CoQA control gap and UltraChat intervals. All 14 CPU tests, lint and rendered Markdown checks passed. The featured release remains separate.
- 20:29 PST — Moved the benchmark into qwen_orpo/ and CPU tests into tests/. Run python -m qwen_orpo.benchmark from the project directory. Kept examples/ independent. Compared all 43 definitions with 8f38648 and checked five CLI entry points, 14 CPU tests and the 128-pair example offline. No GPU rerun for this layout change.
