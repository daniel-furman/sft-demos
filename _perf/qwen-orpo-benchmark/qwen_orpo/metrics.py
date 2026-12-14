"""Summarize per-prompt holdout scores and paired bootstrap intervals."""

from statistics import mean

import numpy as np


def bootstrap(before, after, statistic=np.mean):
    a, b = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if a.shape != b.shape or len(a) < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Expected matching finite scores on at least two examples")
    ids = np.random.default_rng(42).integers(len(a), size=(10_000, len(a)))
    estimates = statistic(b[ids], axis=1) - statistic(a[ids], axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return dict(
        change=float(statistic(b, axis=0) - statistic(a, axis=0)),
        se=float(estimates.std(ddof=1)),
        low=float(low),
        high=float(high),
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
