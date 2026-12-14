"""Check each sample and save the source IDs, exclusions and token counts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .data import (
    DATA_REVISION,
    HH_REVISION,
    TOKENIZER_REVISION,
    MixedPairs,
    load_inputs,
)


def audit(pool, output):
    output.mkdir(parents=True, exist_ok=False)
    targets = {}
    for name, size, hh in (
        ("holdout", 100, 20),
        ("smoke", 2, 1),
        ("example", 128, 26),
        ("micro", 100, 20),
        ("full", 1000, 200),
        ("history", 500, 100),
        ("last", 500, 100),
        ("featured", 10000, 2000),
    ):
        if name == "holdout":
            data, manifest = pool.holdout, pool.holdout_manifest
        elif name == "micro":
            data, manifest = pool.micro()
        else:
            data, manifest = pool.select(name)
        rows = manifest["rows"]
        assert len(data) == len(rows) == size
        assert len(set(data["pair_id"])) == size
        hashes = {r["prompt_hash"] for r in rows}
        assert len(hashes) == size
        assert name == "holdout" or not hashes & pool.reserved
        assert sum(r["source"] == "hh" for r in rows) == hh
        if name == "micro":
            assert sum(r["source"] == "hh" for r in rows[:20]) == 4
        if name in ("history", "last"):
            assert sum(r["prompt_tokens"] > 1024 for r in rows) == (300 if name == "history" else 0)
            assert len({r["source"] for r in rows[:100]}) == 2
            targets[name] = [
                (
                    r["pair_id"],
                    [t for k in ("chosen_labels", "rejected_labels") for t in r[k] if t >= 0],
                )
                for r in data
            ]
            if name == "last":
                assert targets["last"] == targets["history"]
        totals = Counter()
        for row in rows:
            key = row["source"] + ("_long" if row["prompt_tokens"] > 1024 else "_short")
            totals[key + "_pairs"] += 1
            totals[key + "_tokens"] += row["tokens"]
        manifest.update(
            totals=totals,
            seed=42,
            orpo_revision=DATA_REVISION,
            hh_revision=HH_REVISION,
            tokenizer_revision=TOKENIZER_REVISION,
        )
        raw = json.dumps(manifest, sort_keys=True, indent=2).encode() + b"\n"
        (output / f"{name}.json").write_bytes(raw)
        print(
            name, hashlib.sha256(raw).hexdigest(), dict(totals), manifest["exclusions"], flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Write sample manifests to a new directory"
    )
    args = parser.parse_args()
    audit(MixedPairs(*load_inputs()), args.output)
