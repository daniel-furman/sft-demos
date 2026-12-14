"""Run one Qwen4 ORPO training step on one FP8-capable GPU."""

import argparse
from pathlib import Path

from transformers import set_seed

from .data import MAX_LENGTH, MixedPairs, load_inputs
from .training import load_model, make_trainer, run_config, save_result, train_step


def run_smoke():
    set_seed(42)
    tokenizer, data = load_inputs()
    pairs, manifest = MixedPairs(tokenizer, data).select("smoke")
    row = next(r for r in pairs if r["pair_id"] == 18928)
    if any(len(row[f"{side}_input_ids"]) != MAX_LENGTH for side in ("chosen", "rejected")):
        raise ValueError("Expected two full-length sequences")
    model, loaded = load_model()
    trainer = make_trainer(
        model,
        tokenizer,
        pairs,
        max_steps=1,
        gradient_accumulation_steps=2,
        train_sampling_strategy="sequential",
    )
    if list(trainer.train_dataset) != list(pairs):
        raise ValueError("Trainer changed the encoded preference pairs")
    trainer.model.print_trainable_parameters()
    metrics = train_step(trainer)
    metrics.update(
        loaded_GiB=loaded, trainable_params=trainer.model.get_nb_trainable_parameters()[0]
    )
    print(metrics)
    return trainer.model, metrics, dict(run_config(trainer), manifest=manifest, accumulation=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Save metrics and the LoRA adapter in a new local directory"
    )
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output directory")

    model, metrics, config = run_smoke()
    if args.output:
        save_result(model, args.output, metrics, config)


if __name__ == "__main__":
    main()
