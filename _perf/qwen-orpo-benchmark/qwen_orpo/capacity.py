"""Probe the largest microbatch on long pairs, then time candidate sizes without updating weights."""

import argparse
import gc
import math
import time

import torch
from datasets import Dataset
from transformers import set_seed

from .data import FULL_PAIRS, MixedPairs, encode_pair, load_inputs, pair_length
from .training import load_model, make_trainer, train_step


def long_pair(tokenizer, data, index, checkpointing):
    pair = data.shuffle(seed=42)[index]
    limit = 4096 if index == 492 else 9216
    row = encode_pair(tokenizer, pair, max_length=limit, max_prompt=None)
    if row is None:
        raise ValueError("Unexpected sequence length for the pinned dataset")
    print(
        f"pair={index} messages={len(pair['chosen'])} prompt={len(row['prompt_input_ids'])} "
        f"chosen={len(row['chosen_input_ids'])} rejected={len(row['rejected_input_ids'])}"
    )
    model, _ = load_model()
    trainer = make_trainer(
        model,
        tokenizer,
        Dataset.from_list([row]),
        max_length=limit,
        max_steps=1,
        activation_checkpointing=checkpointing,
    )
    if trainer.train_dataset[0] != row:
        raise ValueError("Trainer changed the long conversation")
    try:
        print(train_step(trainer))
    except torch.cuda.OutOfMemoryError:
        print(f"pair={index} CUDA OOM at batch one")
        raise


def auto_batch(model, tokenizer, rows, start, accumulation, checkpointing):
    # Stress the longest batch first, then vary lengths. Retries cannot change weights.
    longest = sorted(rows, key=pair_length, reverse=True)
    sample = longest[:start] + rows[: max(64, 4 * start * accumulation)]
    steps = max(4, math.ceil(64 / (start * accumulation)))
    trainer = make_trainer(
        model,
        tokenizer,
        Dataset.from_list(sample),
        activation_checkpointing=checkpointing,
        train_sampling_strategy="sequential",
        microbatch=start,
        auto_find_batch_size=True,
        max_steps=steps,
        gradient_accumulation_steps=accumulation,
        learning_rate=0.0,
        logging_steps=1,
        seed=42,
    )
    result = trainer.train()
    if result.global_step != steps or not math.isfinite(result.training_loss):
        raise RuntimeError("Automatic batch selection stopped early or returned a nonfinite loss")
    print(f"Trainer started at {start} pairs and settled on {trainer.state.train_batch_size}")


def probe(trainer, rows, sizes=None):
    model = trainer.accelerator.prepare_model(trainer.model)
    optimizer = trainer.create_optimizer()
    for group in optimizer.param_groups:
        group["lr"] = 0.0

    def step(batch):
        model.zero_grad(set_to_none=True)
        inputs = trainer.data_collator(batch)
        inputs = {k: v.cuda() for k, v in inputs.items() if torch.is_tensor(v)}
        loss, _ = trainer.get_batch_loss_metrics(model, inputs)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite probe loss")
        loss.backward()
        trainer._clip_grad_norm(model)
        optimizer.step()  # Allocate AdamW state, with zero learning rate throughout the probe.

    def attempt(size, batches):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            step(batches[0])
            torch.cuda.synchronize()
            start = time.perf_counter()
            for batch in batches:
                step(batch)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        except torch.cuda.OutOfMemoryError:
            print(f"microbatch={size} OOM", flush=True)
            return False
        finally:
            model.zero_grad(set_to_none=True)
        count = sum(map(len, batches))
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(
            f"microbatch={size} pairs={count} seconds={elapsed:.3f} pairs/s={count / elapsed:.3f} "
            f"peak_GiB={peak:.2f}",
            flush=True,
        )
        return True

    longest = sorted(rows, key=pair_length, reverse=True)
    if sizes:
        # Time four complete 20-pair groups at each size, with no partial batches.
        sample = sorted(rows[:80], key=pair_length)
        for size in sizes:
            if attempt(size, [longest[:size]]):
                attempt(size, [sample[i : i + size] for i in range(0, len(sample), size)])
        return
    low, high = 0, 1
    while high <= len(rows) and attempt(high, [longest[:high]]):
        low, high = high, high * 2
    high = min(high, len(rows) + 1)
    while high - low > 1:
        size = (low + high) // 2
        if attempt(size, [longest[:size]]):
            low = size
        else:
            high = size
    if not low:
        raise RuntimeError("A single long pair did not fit")
    print(f"Largest tested long batch: {low}. Timing the same 64 pairs per candidate.", flush=True)
    sample = rows[:64]
    sizes = {1 << i for i in range(7) if 1 << i <= low}
    for size in sorted(sizes | {low}):
        attempt(size, [sample[i : i + size] for i in range(0, len(sample), size)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pair", type=int, choices=(492, 511), help="Train one complete long pair")
    mode.add_argument(
        "--start", type=int, help="Start automatic batch selection at this many pairs"
    )
    parser.add_argument(
        "--accumulation",
        type=int,
        default=1,
        help="Set the number of forward passes per update with --start",
    )
    mode.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        choices=(1, 2, 4, 5, 10, 20),
        help="Compare divisors of 20 on the same 80 length-sorted pairs",
    )
    parser.add_argument(
        "--no-activation-checkpointing",
        dest="activation_checkpointing",
        action="store_false",
        help="Keep activations in GPU memory instead of recomputing them",
    )
    args = parser.parse_args()
    print(f"activation_checkpointing={args.activation_checkpointing}")
    if args.accumulation < 1:
        parser.error("Accumulation must be positive")
    if args.start is not None and not 1 <= args.start <= FULL_PAIRS:
        parser.error("Choose a starting size between 1 and 1,000")
    set_seed(42)
    tokenizer, data = load_inputs()
    if args.pair is not None:
        long_pair(tokenizer, data, args.pair, args.activation_checkpointing)
        return
    train, _ = MixedPairs(tokenizer, data).select("full")
    model, _ = load_model()
    if args.start:
        auto_batch(
            model,
            tokenizer,
            list(train),
            args.start,
            args.accumulation,
            args.activation_checkpointing,
        )
        return
    trainer = make_trainer(
        model, tokenizer, train, max_steps=1, activation_checkpointing=args.activation_checkpointing
    )
    trainer.model.train()
    if args.activation_checkpointing:
        trainer.model.activation_checkpointing_enable()
    probe(trainer, list(trainer.train_dataset), args.sizes)


if __name__ == "__main__":
    main()
