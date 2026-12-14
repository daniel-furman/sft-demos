"""Check the entire pinned sample on CPU without downloading the model."""

import math
import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from trl.experimental.orpo import ORPOConfig

from examples.train import QwenORPOTrainer as ExampleTrainer
from examples.train import encode_pair as example_pair
from examples.train import gpu_settings, training_pairs
from qwen_orpo.benchmark import Timer, count_tokens, main, warm_metrics
from qwen_orpo.data import (
    MixedPairs,
    eligible,
    encode_pair,
    group_by_length,
    load_inputs,
    parse_dialogue,
)
from qwen_orpo.evaluate import compare_arms, controls, history_effect, score, summarize
from qwen_orpo.metrics import bootstrap, evaluate, source_metrics
from qwen_orpo.training import BenchmarkTrainer


class TimingTest(unittest.TestCase):
    def test_first_update_excluded(self):
        timer = Timer(None, full=True)
        args = SimpleNamespace(
            max_steps=3, per_device_train_batch_size=2, gradient_accumulation_steps=2
        )
        rows = [
            dict(pair_id=i, chosen_input_ids=[0] * i, rejected_input_ids=[0]) for i in range(12)
        ]
        trainer = SimpleNamespace(args=args, train_dataset=rows, order=list(reversed(range(12))))
        with (
            patch("qwen_orpo.benchmark.torch.cuda") as cuda,
            patch("qwen_orpo.benchmark.pynvml") as nvml,
            patch("qwen_orpo.benchmark.time.perf_counter", side_effect=[2.0, 6.0]),
        ):
            nvml.nvmlDeviceGetPowerUsage.side_effect = [100000, 200000]
            nvml.nvmlDeviceGetUtilizationRates.return_value.gpu = 85
            for step in range(1, 4):
                timer.on_step_end(args, SimpleNamespace(global_step=step, max_steps=3), None)
            cuda.reset_peak_memory_stats.assert_not_called()
            self.assertEqual(cuda.synchronize.call_count, 2)
        self.assertEqual(
            warm_metrics(trainer, timer),
            dict(
                warm_s=4,
                warm_tokens=36,
                warm_tokens_per_s=9,
                mean_power_W=150,
                mean_gpu_util_pct=85,
            ),
        )
        args.max_steps = 1
        self.assertEqual(warm_metrics(trainer, timer), {})

    def test_checkpointing_flag(self):
        for module in ("benchmark", "capacity"):
            entry = import_module("qwen_orpo." + module)
            for flag, enabled in [([], True), (["--no-activation-checkpointing"], False)]:
                with (
                    patch("sys.argv", [module, *flag]),
                    patch.object(entry, "load_inputs", return_value=(None, None)),
                    patch.object(entry, "MixedPairs") as pool,
                    patch.object(entry, "load_model", return_value=(None, 0)),
                    patch.object(
                        entry, "make_trainer", side_effect=RuntimeError("captured")
                    ) as make,
                ):
                    pool.return_value.micro.return_value = ([], {})
                    pool.return_value.select.return_value = ([], {})
                    with self.assertRaisesRegex(RuntimeError, "captured"):
                        entry.main()
                    self.assertEqual(make.call_args.kwargs["activation_checkpointing"], enabled)


class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer, data = load_inputs()
        cls.pool = MixedPairs(cls.tokenizer, data)
        cls.sample = data.shuffle(seed=42)
        train, manifest = cls.pool.select("full")
        cls.meta = {r["pair_id"]: r for r in manifest["rows"] + cls.pool.holdout_manifest["rows"]}
        cls.shared = cls.pool.holdout
        tiny = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
        )
        cls.trainer = BenchmarkTrainer(
            model=tiny,
            processing_class=cls.tokenizer,
            train_dataset=train,
            eval_dataset=cls.shared,
            args=ORPOConfig(
                output_dir="outputs",
                per_device_eval_batch_size=1,
                use_cpu=True,
                bf16=False,
                report_to="none",
                remove_unused_columns=False,
            ),
        )

    def test_example_parity(self):
        for index in (0, 206, 928, 1226, 1699):
            pair = self.sample[index]
            self.assertEqual(example_pair(self.tokenizer, pair), encode_pair(self.tokenizer, pair))

    def test_smoke_and_exclusions(self):
        pairs, manifest = self.pool.select("smoke")
        self.assertEqual({r["source"] for r in manifest["rows"]}, {"orpo", "hh"})
        self.assertTrue(self.pool.reserved.isdisjoint(r["prompt_hash"] for r in manifest["rows"]))
        row = next(r for r in pairs if r["pair_id"] == 18928)
        self.assertEqual([len(row[s + "_input_ids"]) for s in ("chosen", "rejected")], [1024, 1024])
        pair = self.sample[0]
        pair["rejected"][-1]["content"] = " "
        self.assertEqual(eligible(self.tokenizer, pair), (None, "empty_answer"))

    def test_standalone_mix(self):
        self.assertEqual(gpu_settings("NVIDIA H100 80GB HBM3"), (2, True))
        self.assertEqual(gpu_settings("NVIDIA B300 SXM6 PC"), (5, False))
        with self.assertRaises(ValueError):
            gpu_settings("NVIDIA H100 PCIe")
        expected, _ = self.pool.select("full")
        actual = training_pairs(self.tokenizer, self.pool.sources["orpo"])
        ordered = group_by_length(expected, 20).remove_columns("pair_id")
        self.assertEqual(len(actual), 1000)
        for i, (row, reference) in enumerate(zip(actual, ordered, strict=True)):
            self.assertTrue(row == reference, f"Mismatch at tuned pair {i}")

    def test_microbatch_weighting(self):
        trainer = self.trainer
        trainer.model.eval()
        self.addCleanup(setattr, trainer, "padding_value", trainer.padding_value)
        trainer.padding_value = 0
        rows = list(trainer.train_dataset.select(range(4)))
        self.assertEqual(len({len(r["chosen_input_ids"]) for r in rows}), 4)

        def logp(batch, side):
            ids = batch[side + "_input_ids"]
            logits = trainer.model(input_ids=ids).logits[0, :-1].float()
            return -torch.nn.functional.cross_entropy(logits, batch[side + "_labels"][0, 1:])

        def gradients(size, oracle=False, trainer=trainer):
            trainer.model.zero_grad()
            total = 0
            for i in range(0, 4, size):
                batch = trainer.data_collator(rows[i : i + size])
                for key, values in batch.items():
                    if key.endswith(("_input_ids", "_labels")):
                        batch[key] = torch.where(values >= 0, values % 128, values)
                if oracle:
                    chosen, rejected = logp(batch, "chosen"), logp(batch, "rejected")
                    odds = (
                        chosen
                        - rejected
                        - torch.log1p(-chosen.exp())
                        + torch.log1p(-rejected.exp())
                    )
                    loss = -chosen - trainer.beta * torch.nn.functional.logsigmoid(odds)
                else:
                    loss, _ = trainer.get_batch_loss_metrics(trainer.model, batch)
                (loss * (size / 4)).backward()
                total += loss.item() * (size / 4)
            return total, [
                p.grad.detach().clone() for p in trainer.model.parameters() if p.grad is not None
            ]

        standard = gradients(1)
        torch.testing.assert_close(standard, gradients(4), atol=1e-5, rtol=1e-5)
        example = ExampleTrainer(
            model=trainer.model,
            processing_class=self.tokenizer,
            train_dataset=trainer.train_dataset.select(range(4)),
            args=trainer.args,
        )
        example.padding_value = 0
        torch.testing.assert_close(standard, gradients(2, trainer=example), atol=1e-5, rtol=1e-5)
        self.addCleanup(setattr, trainer, "answer_only", False)
        trainer.answer_only = True
        answer = gradients(1)
        self.assertFalse(math.isclose(standard[0], answer[0], rel_tol=1e-4))
        self.assertTrue(
            any(not torch.allclose(a, b) for a, b in zip(standard[1], answer[1], strict=True))
        )
        torch.testing.assert_close(answer, gradients(4), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(answer, gradients(1, oracle=True), atol=1e-5, rtol=1e-5)

    def test_answer_scoring(self):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return [1, 2, 3]

            def encode(self, *args, **kwargs):
                return [4, 5]

            def decode(self, *args, **kwargs):
                return "café"

        model = self.trainer.model.eval()
        nll, tokens, size = score(model, Tokenizer(), [{"content": "café"}])
        logits = model(input_ids=torch.tensor([[1, 2, 3, 4, 5]])).logits[0]
        expected = -logits.log_softmax(-1)[[2, 3], [4, 5]].sum().item()
        self.assertAlmostEqual(nll, expected, places=5)
        self.assertEqual((tokens, size), (2, 5))
        rows = [dict(id=i, full=r, last=r) for i, r in enumerate([[2, 2, 3], [6, 2, 5]])]
        summary = summarize(rows, rows)
        self.assertAlmostEqual(summary["perplexity"]["full"], math.exp(2))
        self.assertAlmostEqual(summary["bits_per_byte"]["full"], 1 / math.log(2))
        self.assertEqual(summary["perplexity"]["adapter_minus_base"]["se"], 0)

    def test_helpfulness_format(self):
        turns = parse_dialogue(
            "\n\nHuman: hi\n\nAssistant: hello\n\nHuman: why?\n\nAssistant: because"
        )
        self.assertEqual([m["role"] for m in turns], ["user", "assistant"] * 2)
        self.assertEqual(turns[-1]["content"], "because")
        self.assertFalse(parse_dialogue("\n\nHuman: hi\n\nHuman: again"))

    def test_history_effect(self):
        def rows(a, b):
            return [dict(id=i, full=[a, 2, 3], last=[b, 2, 3]) for i in range(3)]

        self.assertEqual(history_effect(rows(2, 4), rows(4, 6))["full_minus_last"]["change"], 0)
        self.assertEqual(history_effect(rows(2, 6), rows(4, 6))["full_minus_last"]["change"], -1)

    def test_controls(self):
        def item(i):
            story = [dict(role="system", content=f"Story {i}")]
            turns = [
                dict(role=r, content=f"{i}-{j}") for j, r in enumerate(["user", "assistant"] * 2)
            ]
            return str(i), story, turns

        for uid, donor, cases in controls([item(0), item(1)]):
            self.assertNotEqual(uid, donor)
            for messages in cases.values():
                self.assertEqual(messages[0]["content"], "Story " + uid)
                self.assertEqual(messages[-2:], cases["full"][-2:])
            self.assertEqual(cases["unrelated"][1]["content"], donor + "-0")

        def rows(full, last, unrelated):
            return [
                dict(id=i, full=[full, 1, 1], last=[last, 1, 1], unrelated=[unrelated, 1, 1])
                for i in range(3)
            ]

        base = rows(2, 3, 3)
        self.assertTrue(compare_arms(rows(1, 3, 3), base, base)["passes_checks"])
        self.assertFalse(compare_arms(rows(3, 6, 5), base, base)["passes_checks"])
        self.assertFalse(compare_arms(rows(1, 3, 1), base, base)["passes_checks"])

    def test_partial_step(self):
        for count, size, flags in [
            (1000, 16, []),
            (1000, 22, []),
            (10000, 22, ["--featured"]),
            (10000, 16, ["--featured"]),
        ]:
            argv = [
                "qwen_orpo.benchmark",
                "full",
                "--output",
                "tmp",
                "--pairs-per-step",
                str(size),
                *flags,
            ]
            with (
                self.subTest(count=count, size=size),
                patch("sys.argv", argv),
                patch("sys.stderr"),
                patch("qwen_orpo.benchmark.load_inputs", return_value=(None, None)),
                patch("qwen_orpo.benchmark.MixedPairs") as pool,
                patch(
                    "qwen_orpo.benchmark.load_model",
                    side_effect=RuntimeError("reached model loading"),
                ),
            ):
                pool.return_value.select.return_value = (range(count), {})
                if count % size:
                    with self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 2)
                else:
                    with self.assertRaisesRegex(RuntimeError, "reached model loading"):
                        main()

    def test_paired_bootstrap(self):
        self.assertEqual(bootstrap([1, 4, 8], [3, 6, 10])["change"], 2)
        self.assertAlmostEqual(bootstrap([1, 4, 8], [3, 6, 10])["se"], 0)

    def test_holdout(self):
        # Fit real sequences into the toy vocabulary while preserving masked labels.
        def shrink(row):
            return {
                key: [v % 128 if v >= 0 else v for v in values]
                for key, values in row.items()
                if key.endswith(("_input_ids", "_labels"))
            }

        prompts = set(map(tuple, self.shared["prompt_input_ids"]))
        self.assertEqual(len(prompts), 100)
        self.assertTrue(
            prompts.isdisjoint(map(tuple, self.trainer.train_dataset["prompt_input_ids"]))
        )
        holdout = self.shared.map(shrink)
        tokens = sum(
            sum(row[s + "_attention_mask"]) for row in holdout for s in ("chosen", "rejected")
        )
        self.assertEqual(count_tokens(holdout, holdout["pair_id"]), tokens)
        old_padding = self.trainer.padding_value
        self.addCleanup(setattr, self.trainer, "padding_value", old_padding)
        self.trainer.padding_value = 0
        metrics = evaluate(self.trainer, holdout)
        self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
        self.assertTrue(0 <= metrics["rewards/accuracies"] <= 1)
        scores = self.trainer.scores
        parts = source_metrics(scores, scores, self.pool.holdout_manifest)
        self.assertAlmostEqual(
            0.8 * parts["orpo/after/loss"] + 0.2 * parts["hh/after/loss"], metrics["loss"], places=5
        )

    def test_native_tokens_survive_trl(self):
        trainer, tokenizer = self.trainer, self.tokenizer
        self.assertEqual((len(trainer.train_dataset), len(trainer.eval_dataset)), (1000, 100))
        encoder = import_module(type(tokenizer).__module__).Qwen4ChatEncoder(tokenizer)
        rows = sorted([*trainer.train_dataset, *trainer.eval_dataset], key=lambda r: r["pair_id"])
        self.assertEqual(len({r["pair_id"] for r in rows}), 1100)
        for row in rows:
            with self.subTest(pair=row["pair_id"]):
                meta = self.meta[row["pair_id"]]
                pair = self.pool.pair(meta["source"], meta["source_row_id"])
                self.assertEqual(pair["chosen"][:-1], pair["rejected"][:-1])
                prompt = tokenizer.apply_chat_template(
                    pair["chosen"][:-1],
                    tokenize=True,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
                self.assertLessEqual(len(prompt), 512)
                self.assertEqual(row["prompt_input_ids"], prompt)
                self.assertEqual(row["prompt_attention_mask"], [1] * len(prompt))
                self.assertNotEqual(row["chosen_labels"], row["rejected_labels"])
                batch = trainer.concatenated_inputs(
                    trainer.data_collator([row]),
                    is_encoder_decoder=False,
                    padding_value=trainer.padding_value,
                    device="cpu",
                )
                for i, side in enumerate(("chosen", "rejected")):
                    self.assertEqual(pair[side][-1]["role"], "assistant")
                    ids = tokenizer.apply_chat_template(
                        pair[side],
                        tokenize=True,
                        enable_thinking=False,
                        add_generation_prompt=False,
                    )
                    self.assertLessEqual(len(ids), 1024)
                    self.assertEqual(ids[: len(prompt)], prompt)
                    self.assertEqual(ids[-2:], [tokenizer.eos_token_id, 198])
                    answer = ids[len(prompt) :]
                    self.assertTrue(answer[:-2])
                    self.assertEqual(answer.count(tokenizer.eos_token_id), 1)
                    mask = batch["concatenated_attention_mask"][i]
                    padding = len(mask) - len(ids)
                    self.assertEqual(mask.tolist(), [1] * len(ids) + [0] * padding)
                    self.assertEqual(batch["concatenated_input_ids"][i, : len(ids)].tolist(), ids)
                    # Independently reconstruct Qwen's loss mask for the final assistant turn.
                    segments = encoder.encode(
                        pair[side], add_generation_prompt=False, enable_thinking=False
                    )
                    labels = []
                    for segment in segments:
                        tokens = tokenizer.tokenize_segment(
                            segment.text, allow_special=segment.allow_special
                        )
                        labels.extend(tokens if segment.trainable else [-100] * len(tokens))
                    labels[: len(prompt)] = [-100] * len(prompt)
                    self.assertEqual(labels[len(prompt) :], answer[:-1] + [-100])
                    labels.extend([-100] * padding)
                    self.assertEqual(batch["concatenated_labels"][i].tolist(), labels)
        print(f"Verified {len(rows)} pairs through TRL and native Qwen masks")
