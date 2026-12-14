"""Score CoQA and UltraChat answers and measure how much earlier turns help."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import PeftConfig, PeftModel
from trl.experimental.orpo import ORPOConfig

from .data import TOKENIZER_REVISION, MixedPairs, load_inputs, parse_dialogue
from .metrics import bootstrap, evaluate, source_metrics
from .training import MODEL, MODEL_REVISION, BenchmarkTrainer, load_model

COQA = "0d9e9952f1ef6e5415492d3d84b5873259137e3c"
ULTRA = "8049631c405ae6576f93f445c6b8166f76f5505a"


def encode(tokenizer, messages):
    prefix = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    answer = messages[-1]["content"]
    if hasattr(tokenizer, "tokenize_segment"):
        ids = tokenizer.tokenize_segment(answer, allow_special=False)
    else:
        ids = tokenizer.encode(answer, add_special_tokens=False)
    if not prefix or not ids or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != answer:
        raise ValueError("Tokenizer changed the reference answer")
    return prefix, ids


def controls(examples):
    # Pair neighbors by length of the prior dialogue. Swap only the earlier turns.
    ordered = sorted(examples, key=lambda x: sum(len(m["content"]) for m in x[2][:-2]))
    if len(ordered) % 2:
        raise ValueError("History swaps need an even number of conversations")
    result = []
    for i, (uid, story, turns) in enumerate(ordered):
        donor, _, other = ordered[i ^ 1]
        if uid == donor or turns[:-2] == other[:-2]:
            raise ValueError("Unrelated history must come from a distinct conversation")
        result.append(
            (
                uid,
                donor,
                dict(
                    full=story + turns,
                    last=story + turns[-2:],
                    unrelated=story + other[:-2] + turns[-2:],
                ),
            )
        )
    return result


def sample(tokenizer, pool):
    def key(text):
        return " ".join(text.casefold().split())

    seen = set()
    for row in pool.sources["orpo"]["chosen"]:
        seen.update(key(m["content"]) for m in row if m["role"] == "user")
    for line in pool.sources["hh"]["chosen"]:
        seen.update(key(m["content"]) for m in parse_dialogue(line) if m["role"] == "user")

    groups = {"coqa": [], "short": [], "long": []}
    stories = set()
    coqa = load_dataset("stanfordnlp/coqa", revision=COQA, split="validation", token=False)
    for row in coqa.shuffle(seed=42):
        story = row["story"].strip()
        uid = hashlib.sha256(key(story).encode()).hexdigest()
        questions, answers = row["questions"], row["answers"]["input_text"]
        if (
            not story
            or uid in stories
            or len(questions) < 2
            or len(questions) != len(answers)
            or key(story) in seen
            or key(questions[-1]) in seen
        ):
            continue
        turns = []
        for question, answer in zip(questions, answers, strict=True):
            turns.extend(
                [dict(role="user", content=question), dict(role="assistant", content=answer)]
            )
        prefix = [dict(role="system", content="Answer using this passage.\n\n" + story)]
        if (
            not all(m["content"].strip() for m in turns)
            or sum(map(len, encode(tokenizer, prefix + turns))) > 4096
        ):
            continue
        groups["coqa"].append((uid, prefix, turns))
        stories.add(uid)
        if len(stories) == 100:
            break
    if len(stories) != 100:
        raise ValueError("Insufficient distinct CoQA stories")

    test = load_dataset(
        "HuggingFaceH4/ultrachat_200k", revision=ULTRA, split="test_sft", token=False
    )
    for row in test.shuffle(seed=42):
        turns = row["messages"]
        if len(turns) < 4 or [m["role"] for m in turns[-2:]] != ["user", "assistant"]:
            continue
        users = {key(m["content"]) for m in turns if m["role"] == "user"}
        if seen & users or not turns[-1]["content"].strip():
            continue
        prefix, answer = encode(tokenizer, turns)
        if len(prefix) + len(answer) > 4096:
            continue
        if len(prefix) + len(answer) <= 1024:
            group = "short"
        elif len(prefix) > 1024:
            group = "long"
        else:
            continue
        if len(groups[group]) < 50:
            groups[group].append((str(row["prompt_id"]), [], turns))
            seen.update(users)
        if len(groups["short"]) == len(groups["long"]) == 50:
            return {name: controls(items) for name, items in groups.items()}
    raise ValueError("Insufficient distinct conversations")


@torch.inference_mode()
def score(model, tokenizer, messages):
    prefix, answer = encode(tokenizer, messages)
    ids = torch.tensor([prefix + answer], device=model.device)
    logits = model(input_ids=ids, use_cache=False).logits[0, len(prefix) - 1 : -1]
    nll = sum(
        torch.nn.functional.cross_entropy(z.float(), y, reduction="sum")
        for z, y in zip(logits.split(128), ids[0, len(prefix) :].split(128), strict=True)
    )
    if not torch.isfinite(nll):
        raise FloatingPointError("Nonfinite answer NLL")
    return [nll.item(), len(answer), len(messages[-1]["content"].encode())]


def perplexity(values, axis):
    nll, tokens, _ = np.moveaxis(values.sum(axis=axis), -1, 0)
    return np.exp(nll / tokens)


def bits_per_byte(values, axis):
    nll, _, size = np.moveaxis(values.sum(axis=axis), -1, 0)
    return nll / (size * math.log(2))


def history_effect(rows, control):
    """Paired change in per-answer mean NLL, giving each conversation equal weight."""
    if [r["id"] for r in rows] != [r["id"] for r in control]:
        raise ValueError("Mismatched conversations")

    def nll(data, key):
        return np.array([r[key][0] / r[key][1] for r in data])

    effects = {}
    for key in ("full", "last", "unrelated"):
        if key not in rows[0]:
            continue
        a, b = nll(control, key), nll(rows, key)
        effects[key] = bootstrap(a, b)
        if key != "full":
            effects["full_minus_" + key] = bootstrap(
                nll(control, "full") - a, nll(rows, "full") - b
            )
    return effects


def summarize(rows, base=None):
    result = {}
    for metric in (perplexity, bits_per_byte):
        full = np.array([r["full"] for r in rows])
        last = [r["last"] for r in rows]
        stats = {
            "full": float(metric(full, 0)),
            "last": float(metric(np.array(last), 0)),
            "full_minus_last": bootstrap(last, full, metric),
        }
        if base is not None:
            if [r["id"] for r in rows] != [r["id"] for r in base]:
                raise ValueError("Mismatched conversations")
            stats["adapter_minus_base"] = bootstrap([r["full"] for r in base], full, metric)
            stats["adapter_minus_base_last"] = bootstrap([r["last"] for r in base], last, metric)
        if "unrelated" in rows[0]:
            stats["full_minus_unrelated"] = bootstrap([r["unrelated"] for r in rows], full, metric)
        result[metric.__name__] = stats
    if base is not None:
        result["paired_nll"] = history_effect(rows, base)
    return result


def compare_arms(full, last, base):
    effect = history_effect(full, last)
    against_base = history_effect(full, base)

    def nll(condition):
        return [row[condition][0] / row[condition][1] for row in full]

    control = bootstrap(nll("unrelated"), nll("full"))
    return dict(
        full_arm_minus_last_arm=effect,
        full_arm_minus_base=against_base,
        full_arm_context_control=control,
        passes_checks=(
            effect["full_minus_last"]["high"] < 0
            and effect["full"]["change"] <= 0
            and against_base["full"]["change"] <= 0
            and control["high"] < 0
        ),
    )


def shared_holdout(model, tokenizer, pool, before):
    holdout = pool.holdout
    trainer = BenchmarkTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=holdout,
        args=ORPOConfig(
            output_dir="outputs",
            per_device_eval_batch_size=1,
            bf16=True,
            remove_unused_columns=False,
            report_to="none",
        ),
    )
    if before is None:
        with model.disable_adapter():
            evaluate(trainer, holdout)
            before = trainer.scores
    evaluate(trainer, holdout)
    after = trainer.scores
    delta = {
        k: bootstrap([before[i][k] for i in before], [after[i][k] for i in before])
        for k in next(iter(before.values()))
    }
    return dict(
        before=before,
        after=after,
        delta=delta,
        by_source=source_metrics(before, after, pool.holdout_manifest),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter", nargs="+", type=Path, help="Score one or more local Qwen adapter directories"
    )
    parser.add_argument(
        "--history-arms",
        nargs=2,
        type=Path,
        metavar=("FULL", "LAST"),
        help="Compare full-history and last-turn adapters on the same stories",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Write scores to a new directory"
    )
    args = parser.parse_args()
    paths = (args.adapter or []) + (args.history_arms or [])
    if len({"base", "comparison", *(p.name for p in paths)}) != len(paths) + 2:
        parser.error("Choose distinct directory names other than base and comparison")
    if args.history_arms:
        full, last = [
            json.loads((p / "metrics.json").read_text())["config"] for p in args.history_arms
        ]
        if (full["history"], last["history"]) != ("full", "last") or full["pair_ids"] != last[
            "pair_ids"
        ]:
            parser.error("Pass matched full-history and last-turn adapters in that order")
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer, training = load_inputs()
    pool = MixedPairs(tokenizer, training)
    groups = sample(tokenizer, pool)
    model, _ = load_model()
    model.eval()
    reference = {}
    before = None
    arms = []
    for path in [None, *paths]:
        name = path.name if path else "base"
        report = dict(
            model=MODEL,
            revision=MODEL_REVISION,
            selection_tokenizer=TOKENIZER_REVISION,
            data_revision=ULTRA,
            coqa_revision=COQA,
            seed=42,
        )
        if path:
            cfg = PeftConfig.from_pretrained(str(path.resolve(strict=True)), local_files_only=True)
            if (cfg.base_model_name_or_path, cfg.revision) != (MODEL, MODEL_REVISION):
                raise ValueError("Adapter does not match the pinned Qwen base")
            report["adapter_sha256"] = hashlib.sha256(
                (path / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
            model = PeftModel.from_pretrained(
                model, str(path.resolve()), local_files_only=True
            ).eval()
        for group, examples in groups.items():
            rows = [
                {
                    "id": uid,
                    "donor": donor,
                    **{k: score(model, tokenizer, turns) for k, turns in variants.items()},
                }
                for uid, donor, variants in examples
            ]
            stats = summarize(rows, reference.get(group))
            print(name, group, stats, flush=True)
            report[group] = dict(summary=stats, scores=rows)
            reference.setdefault(group, rows)
        if path:
            report["holdout"] = shared_holdout(model, tokenizer, pool, before)
            before = report["holdout"]["before"]
        with (args.output / f"{name}.json").open("x") as out:
            json.dump(report, out, allow_nan=False, indent=2)
        if path:
            if args.history_arms and path in args.history_arms:
                arms.append(report["coqa"]["scores"])
            model = model.unload().eval()
    if args.history_arms:
        comparison = compare_arms(*arms, reference["coqa"])
        (args.output / "comparison.json").write_text(
            json.dumps(comparison, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
