"""Load the pinned tokenizer and construct matched preference samples."""

import hashlib
import json
import random
import re
from collections import Counter

from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

FULL_PAIRS = 1000
MAX_LENGTH = 1024
TOKENIZER_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
DATA_REVISION = "0f72511202b8f093e9be60e1683d84b046062e36"
HH_REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"


def load_inputs():
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen4-35B-A3B",
        revision=TOKENIZER_REVISION,
        trust_remote_code=True,
        token=False,
    )
    data = load_dataset(
        "mlabonne/orpo-dpo-mix-40k",
        split="train",
        token=False,
        revision=DATA_REVISION,
    )
    return tokenizer, data


def pair_length(row):
    return max(len(row["chosen_input_ids"]), len(row["rejected_input_ids"]))


def group_by_length(data, pairs_per_step):
    # Shuffle whole updates so both cards see identical pairs regardless of microbatch size.
    indices = sorted(range(len(data)), key=lambda i: pair_length(data[i]))
    groups = [indices[i : i + pairs_per_step] for i in range(0, len(data), pairs_per_step)]
    random.Random(42).shuffle(groups)
    return data.select([i for group in groups for i in group])


def parse_dialogue(text):
    parts = re.split(r"\n\n(Human|Assistant):", text)
    if parts[0].strip() or len(parts) % 4 != 1:
        return []
    messages = []
    for i, (role, content) in enumerate(zip(parts[1::2], parts[2::2], strict=True)):
        if role != ("Human", "Assistant")[i % 2] or not content.strip():
            return []
        messages.append({"role": ("user", "assistant")[i % 2], "content": content.strip()})
    return messages


def eligible(tokenizer, pair, *, truncate=False, max_length=MAX_LENGTH, max_prompt=512):
    for side in ("chosen", "rejected"):
        messages = pair.get(side)
        if (
            not messages
            or len(messages) < 2
            or messages[-1]["role"] != "assistant"
            or messages[-2]["role"] != "user"
        ):
            return None, "malformed_dialogue"
        if not (messages[-1]["content"] or "").strip():
            return None, "empty_answer"
        if any(not (m["content"] or "").strip() for m in messages[:-1]):
            return None, "malformed_dialogue"
    history = pair["chosen"][:-1]
    if history != pair["rejected"][:-1]:
        return None, "prompt_mismatch"
    if pair["chosen"][-1]["content"].strip() == pair["rejected"][-1]["content"].strip():
        return None, "identical_answers"

    def encode(messages, generate=False):
        return tokenizer.apply_chat_template(
            messages, enable_thinking=False, add_generation_prompt=generate, tokenize=True
        )

    prompt = encode(history, generate=True)
    if max_prompt is not None and len(prompt) > max_prompt:
        return None, "over_max_prompt"
    if not prompt:
        raise ValueError("Empty prompt")
    row = {"prompt_input_ids": prompt, "prompt_attention_mask": [1] * len(prompt)}
    for side in ("chosen", "rejected"):
        full = encode(pair[side])
        if full[: len(prompt)] != prompt:
            raise ValueError(f"The {side} sequence does not start with the shared prompt")
        # The pinned template ends assistant turns with <|im_end|> followed by a newline.
        if full[-2:] != [tokenizer.eos_token_id, 198]:
            raise ValueError(f"Unexpected {side} turn ending")
        if len(full) > max_length and not truncate:
            return None, "over_max_length"
        ids = full[:max_length]
        answer = ids[len(prompt) :]
        if not answer or answer == [tokenizer.eos_token_id, 198]:
            return None, "empty_answer"
        row[f"{side}_input_ids"] = ids
        row[f"{side}_attention_mask"] = [1] * len(ids)
        labels = [-100] * len(prompt) + answer
        if len(ids) == len(full):
            labels[-1] = -100  # Qwen scores the turn terminator but masks the following newline.
        row[f"{side}_labels"] = labels
    if row["chosen_labels"] == row["rejected_labels"]:
        return None, "identical_answers"
    return row, None


def encode_pair(tokenizer, pair, **limits):
    return eligible(tokenizer, pair, **limits)[0]


def prompt_key(messages):
    turns = [(m["role"], " ".join(m["content"].casefold().split())) for m in messages]
    return hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode()).hexdigest()


def helpful_data():
    path = hf_hub_download(
        "Anthropic/hh-rlhf",
        "helpful-base/train.jsonl.gz",
        repo_type="dataset",
        revision=HH_REVISION,
        token=False,
    )
    return load_dataset("json", data_files=path, split="train")


class MixedPairs:
    """Reserve the shared holdout once. Each preset starts from the same two shuffled sources."""

    def __init__(self, tokenizer, data):
        self.tokenizer = tokenizer
        self.sources = {"orpo": data, "hh": helpful_data()}
        self.order = {
            s: Dataset.from_dict({"id": range(len(d))}).shuffle(seed=42)["id"][:]
            for s, d in self.sources.items()
        }
        self.reserved = set()
        self.holdout, self.holdout_manifest = self.select("holdout")
        self.reserved = {r["prompt_hash"] for r in self.holdout_manifest["rows"]}

    def pair(self, source, index):
        item = self.sources[source][index]
        if source == "hh":
            return {s: parse_dialogue(item[s]) for s in ("chosen", "rejected")}
        return item

    def select(self, preset):
        quotas = {
            "holdout": (80, 20),
            "example": (102, 26),
            "full": (800, 200),
            "featured": (8000, 2000),
            "smoke": (1, 1),
            "last": (400, 100),
            "history": (400, 100),
        }
        seen = self.reserved.copy()
        selected, counts = [], {}
        history = preset in ("history", "last")
        wide = history or preset == "featured"
        for source, goal in zip(("orpo", "hh"), quotas[preset], strict=True):
            excluded = Counter()
            counts[source] = excluded
            regular, long = [], []
            ids = self.order[source]
            if preset == "smoke":
                # Original ORPO stress case and the longest eligible helpful-base pair.
                ids = [18928] if source == "orpo" else [ids[10696]]
            for index in ids:
                pair = self.pair(source, index)
                row, reason = eligible(
                    self.tokenizer,
                    pair,
                    max_length=4096 if wide else 1024,
                    max_prompt=None if wide else 512,
                    truncate=preset == "smoke" and source == "orpo",
                )
                if reason:
                    excluded[reason] += 1
                    continue
                messages = pair["chosen"][:-1]
                key = prompt_key(messages)
                keys = {key}
                prioritize = len(messages) >= 3 and len(row["prompt_input_ids"]) > 1024
                if history:
                    if len(messages) < 3:
                        excluded["single_turn"] += 1
                        continue
                    last, reason = eligible(
                        self.tokenizer, {s: pair[s][-2:] for s in ("chosen", "rejected")}
                    )
                    if reason:
                        excluded["last_" + reason] += 1
                        continue
                    for side in ("chosen_labels", "rejected_labels"):
                        if [v for v in row[side] if v >= 0] != [v for v in last[side] if v >= 0]:
                            raise ValueError("History changed the final answer tokens")
                    keys.add(prompt_key(messages[-1:]))
                    if preset == "last":
                        row, key = last, prompt_key(messages[-1:])
                if seen & keys:
                    excluded["duplicate_prompt"] += 1
                    continue
                bucket = long if wide and prioritize else regular
                limit = (300 if source == "orpo" else 0) if bucket is long else 100
                if (history and len(bucket) >= limit) or (not history and len(bucket) >= goal):
                    excluded["quota"] += 1
                    continue
                seen.update(keys)
                pid = index + (len(self.sources["orpo"]) if source == "hh" else 0)
                meta = dict(
                    source=source,
                    source_row_id=index,
                    pair_id=pid,
                    prompt_hash=key,
                    prompt_tokens=len(row["prompt_input_ids"]),
                    tokens=len(row["chosen_input_ids"]) + len(row["rejected_input_ids"]),
                )
                bucket.append((dict(pair_id=pid, **row), meta))
                if len(regular) + len(long) == goal and preset != "featured":
                    break
            if len(long) + len(regular) < goal:
                raise ValueError(f"Insufficient {source} pairs for {preset}")
            excluded["quota"] += len(regular) + len(long) - goal
            selected.extend((long + regular)[:goal])
        random.Random(42).shuffle(selected)
        rows, manifest = zip(*selected, strict=True)
        return Dataset.from_list(list(rows)), dict(rows=list(manifest), exclusions=counts)

    def micro(self):
        pool, manifest = self.select("full")
        rows = manifest["rows"]
        ids = [
            i
            for s, n in (("orpo", 80), ("hh", 20))
            for i in [j for j, row in enumerate(rows) if row["source"] == s][:n]
        ]
        # Keep the same 80/20 split during warmup and timing.
        warm, timed = ids[:16] + ids[80:84], ids[16:80] + ids[84:]
        rng = random.Random(42)
        rng.shuffle(warm)
        rng.shuffle(timed)
        manifest["rows"] = [rows[i] for i in warm + timed]
        return pool.select(warm + timed), manifest
