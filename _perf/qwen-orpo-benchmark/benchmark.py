"""Benchmark Qwen4 ORPO or train a LoRA adapter on 1,000 or 10,000 pairs."""

import argparse
import json
import math
import random
import time
from pathlib import Path
from statistics import mean

import pynvml
import torch
from transformers import TrainerCallback, set_seed

from history import MixedPairs
from smoke import (
    QwenORPOTrainer,
    load_inputs,
    load_model,
    make_trainer,
    run_config,
    save_result,
)
from uncertainty import bootstrap

WARMUP = 5
STEPS = 20
MICRO_PAIRS_PER_STEP = 4
FULL_PAIRS = 1000


def pair_length(row):
    return max(len(row["chosen_input_ids"]), len(row["rejected_input_ids"]))


def group_by_length(data, pairs_per_step):
    # Shuffle whole updates so both cards see identical pairs regardless of microbatch size.
    indices = sorted(range(len(data)), key=lambda i: pair_length(data[i]))
    groups = [indices[i:i + pairs_per_step] for i in range(0, len(data), pairs_per_step)]
    random.Random(42).shuffle(groups)
    return data.select([i for group in groups for i in group])


class BenchmarkTrainer(QwenORPOTrainer):
    def get_batch_loss_metrics(self, model, batch, train_eval="train"):
        loss, metrics = super().get_batch_loss_metrics(model, batch, train_eval)
        if train_eval == "eval":
            pair_id, = batch["pair_id"]
            self.scores[pair_id] = {
                "loss": loss.item(), "accuracy": metrics["eval_rewards/accuracies"],
                "nll_loss": metrics["eval_nll_loss"], "margin": metrics["eval_rewards/margins"],
            }
        return loss, metrics

    def training_step(self, model, inputs, num_items_in_batch=None):
        # The collator preserves each row ID. Count tokens from the unpadded source rows.
        self.order.extend(inputs.pop("pair_id"))
        loss = super().training_step(model, inputs, num_items_in_batch)
        if not torch.isfinite(loss).all():
            raise FloatingPointError(f"Nonfinite loss in the batch ending with pair {self.order[-1]}")
        return loss


class Timer(TrainerCallback):
    def __init__(self, gpu, *, full=False):
        self.full = full
        self.skip = 1 if full else WARMUP
        self.gpu = gpu
        self.power = []
        self.utilization = []

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step == self.skip:
            torch.cuda.synchronize()
            if not self.full:
                torch.cuda.reset_peak_memory_stats()
            self.start = time.perf_counter()
        elif step > self.skip:
            if step == state.max_steps:
                torch.cuda.synchronize()
                self.seconds = time.perf_counter() - self.start
                self.allocated = torch.cuda.max_memory_allocated() / 2**30
                self.reserved = torch.cuda.max_memory_reserved() / 2**30
            self.power.append(pynvml.nvmlDeviceGetPowerUsage(self.gpu) / 1000)
            self.utilization.append(pynvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu)


def train(trainer):
    trainer.order = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if result.global_step != trainer.args.max_steps or not math.isfinite(result.training_loss):
        raise RuntimeError("Training stopped early or returned a nonfinite loss")
    return dict(train_s=elapsed, loss=result.training_loss)


def count_tokens(dataset, order):
    lengths = {
        row["pair_id"]: len(row["chosen_input_ids"]) + len(row["rejected_input_ids"])
        for row in dataset
    }
    return sum(lengths[i] for i in order)


def measure(trainer, timer):
    metrics = train(trainer)
    order = trainer.order[WARMUP * MICRO_PAIRS_PER_STEP:]
    if len(order) != STEPS * MICRO_PAIRS_PER_STEP or len(timer.power) != STEPS:
        raise RuntimeError("Incomplete timing window")
    tokens = count_tokens(trainer.train_dataset, order)
    return dict(
        **metrics, timed_s=timer.seconds,
        pairs=len(order), tokens=tokens, pairs_per_s=len(order) / timer.seconds,
        tokens_per_s=tokens / timer.seconds, peak_allocated_GiB=timer.allocated,
        peak_reserved_GiB=timer.reserved, mean_power_W=mean(timer.power),
        mean_gpu_util_pct=mean(timer.utilization),
    )


def evaluate(trainer, holdout):
    trainer.scores = {}
    result = trainer.evaluate(eval_dataset=holdout)
    if set(trainer.scores) != set(holdout["pair_id"]):
        raise RuntimeError("Incomplete holdout evaluation")
    keys = ("loss", "rewards/accuracies", "rewards/margins", "nll_loss")
    return {key: result["eval_" + key] for key in keys}


def source_metrics(before, after, manifest):
    metrics = {}
    for source in ("orpo", "hh"):
        ids = [r["pair_id"] for r in manifest["rows"] if r["source"] == source]
        for metric in ("loss", "accuracy", "margin", "nll_loss"):
            for stage, scores in (("before", before), ("after", after)):
                metrics[f"{source}/{stage}/{metric}"] = mean(scores[i][metric] for i in ids)
    return metrics


def warm_metrics(trainer, timer):
    # The first optimizer update can contain several forward and backward passes.
    if trainer.args.max_steps == 1:
        return {}
    if len(timer.power) != trainer.args.max_steps - 1:
        raise RuntimeError("Incomplete post-first-step timing window")
    batch = trainer.args.per_device_train_batch_size * trainer.args.gradient_accumulation_steps
    tokens = count_tokens(trainer.train_dataset, trainer.order[batch:])
    return dict(warm_s=timer.seconds, warm_tokens=tokens, warm_tokens_per_s=tokens / timer.seconds,
                mean_power_W=mean(timer.power), mean_gpu_util_pct=mean(timer.utilization))


def train_full(trainer, holdout, timer):
    before = evaluate(trainer, holdout)
    initial = trainer.scores
    metrics = train(trainer)
    if sorted(trainer.order) != sorted(trainer.train_dataset["pair_id"]):
        raise RuntimeError("Expected exactly one visit per training pair")
    tokens = count_tokens(trainer.train_dataset, trainer.order)
    metrics.update(
        **warm_metrics(trainer, timer),
        pairs=len(trainer.order), tokens=tokens, tokens_per_s=tokens / metrics["train_s"],
        peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
    )
    after = evaluate(trainer, holdout)
    trainer.holdout = {"before": initial, "after": trainer.scores}
    for key in ("loss", "accuracy", "margin", "nll_loss"):
        stats = bootstrap([initial[i][key] for i in initial], [trainer.scores[i][key] for i in initial])
        metrics.update({f"delta/{key}/{k}": v for k, v in stats.items()})
    for key in before:
        metrics[f"before/{key}"] = before[key]
        metrics[f"after/{key}"] = after[key]
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=("micro", "full"), default="micro", nargs="?")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--history", choices=("full", "last"), help="Train on 500 matched conversations and score only the final answers")
    source.add_argument("--featured", action="store_true", help="Train on 10,000 prompts with up to 4,096 tokens per branch")
    parser.add_argument("--microbatch", type=int, default=1, help="Pairs per forward pass for full training")
    parser.add_argument("--pairs-per-step", type=int, default=MICRO_PAIRS_PER_STEP, help="Pairs per optimizer update for full training")
    parser.add_argument("--group-by-length", action="store_true",
                        help="Group similar lengths within each optimizer update for full training")
    parser.add_argument("--no-activation-checkpointing", dest="activation_checkpointing",
                        action="store_false", help="Keep activations in GPU memory instead of recomputing them")
    parser.add_argument("--output", type=Path, help="Save metrics and the adapter in a new directory")
    args = parser.parse_args()
    full = args.preset == "full"
    if not full and (args.featured or args.history or args.group_by_length or args.microbatch != 1 or args.pairs_per_step != MICRO_PAIRS_PER_STEP):
        parser.error("Use full to change the sample, order or batch size.")
    if not 1 <= args.microbatch <= args.pairs_per_step <= FULL_PAIRS or args.pairs_per_step % args.microbatch:
        parser.error("Set --pairs-per-step to 1–1,000 and --microbatch to a positive divisor")
    if args.history and (args.group_by_length or args.pairs_per_step != 4 or args.microbatch != 1):
        parser.error("History comparisons use one pair per pass and four per update in seeded random order")
    if full and not args.output:
        parser.error("Choose --output to save the trained adapter")
    if args.output and args.output.exists():
        parser.error("Choose a new output directory")
    set_seed(42)
    tokenizer, data = load_inputs()
    pool = MixedPairs(tokenizer, data)
    if full:
        preset = {"full": "history", "last": "last"}.get(args.history, "featured" if args.featured else "full")
        train_data, manifest = pool.select(preset)
    else:
        train_data, manifest = pool.micro()
    if len(train_data) % args.pairs_per_step:
        parser.error(f"Pairs per step must divide {len(train_data):,} evenly")
    if args.group_by_length:
        train_data = group_by_length(train_data, args.pairs_per_step)
    steps = len(train_data) // args.pairs_per_step if full else WARMUP + STEPS
    model, loaded = load_model()
    trainer = make_trainer(
        model, tokenizer, train_data, trainer_cls=BenchmarkTrainer,
        max_length=4096 if args.featured or args.history else 1024,
        max_steps=steps, activation_checkpointing=args.activation_checkpointing,
        microbatch=args.microbatch, gradient_accumulation_steps=args.pairs_per_step // args.microbatch,
        train_sampling_strategy="sequential",
        per_device_eval_batch_size=1,
        warmup_steps=max(1, round(0.04 * steps)) if full else 10, lr_scheduler_type="linear", seed=42, logging_steps=1,
    )
    trainer.answer_only = bool(args.history)
    trainer.model.print_trainable_parameters()
    pynvml.nvmlInit()
    try:
        uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        gpu = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid)
        timer = Timer(gpu, full=full)
        trainer.add_callback(timer)
        if full:
            metrics = train_full(trainer, pool.holdout, timer)
            metrics.update(source_metrics(**trainer.holdout, manifest=pool.holdout_manifest))
        else:
            metrics = measure(trainer, timer)
    finally:
        pynvml.nvmlShutdown()
    if not all(torch.isfinite(param).all() for param in trainer.model.parameters() if param.requires_grad):
        raise RuntimeError("Nonfinite adapter weights")
    metrics.update(loaded_GiB=loaded, trainable_params=trainer.model.get_nb_trainable_parameters()[0])
    print(metrics)
    if args.output:
        config = run_config(trainer)
        config.update(
            microbatch=args.microbatch, accumulation=trainer.args.gradient_accumulation_steps,
            lr_warmup_steps=trainer.args.warmup_steps, history=args.history, nll_weighting="answer" if args.history else "pair",
            preset=args.preset, featured=args.featured, warmup=0 if full else WARMUP, steps=trainer.args.max_steps if full else STEPS,
            group_by_length=args.group_by_length, pair_ids=trainer.order,
        )
        if trainer.order != list(train_data["pair_id"]):
            raise RuntimeError("Trainer processed pairs in a different order than the manifest")
        meta = {row["pair_id"]: row for row in manifest["rows"]}
        manifest["rows"] = [meta[i] for i in trainer.order]
        manifest["holdout"] = pool.holdout_manifest
        save_result(trainer.model, args.output, metrics, config)
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if full:
            (args.output / "holdout.json").write_text(json.dumps(trainer.holdout, allow_nan=False) + "\n")
        trainer.state.save_to_json(str(args.output / "trainer_state.json"))


if __name__ == "__main__":
    main()
