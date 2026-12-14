"""Train a Qwen4 LoRA adapter on 128 preference pairs with one GPU."""

import math
import re

import torch
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from peft import LoraConfig
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration, set_seed
from trl.experimental.orpo import ORPOConfig, ORPOTrainer

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
MODEL_REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
TOKENIZER_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
HH_REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
MAX_LENGTH = 1024
DATA_REVISION = "0f72511202b8f093e9be60e1683d84b046062e36"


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


def encode_pair(tokenizer, pair):
    history = pair["chosen"][:-1]
    if history != pair["rejected"][:-1]:
        raise ValueError("The chosen and rejected responses have different prompts")

    def encode(messages, generate=False):
        return tokenizer.apply_chat_template(
            messages, enable_thinking=False, add_generation_prompt=generate, tokenize=True
        )

    prompt = encode(history, generate=True)
    if len(prompt) > 512:
        return None
    if not prompt:
        raise ValueError("Empty prompt")
    row = {"prompt_input_ids": prompt, "prompt_attention_mask": [1] * len(prompt)}
    for side in ("chosen", "rejected"):
        ids = encode(pair[side])
        if ids[: len(prompt)] != prompt:
            raise ValueError(f"The {side} sequence does not start with the shared prompt")
        # The pinned template ends assistant turns with <|im_end|> followed by a newline.
        if ids[-2:] != [tokenizer.eos_token_id, 198]:
            raise ValueError(f"Unexpected {side} turn ending")
        if len(ids) > MAX_LENGTH:
            return None
        answer = ids[len(prompt) :]
        if not answer or answer == [tokenizer.eos_token_id, 198]:
            raise ValueError(f"Empty {side} response")
        row[f"{side}_input_ids"] = ids
        row[f"{side}_attention_mask"] = [1] * len(ids)
        labels = [-100] * len(prompt) + answer
        labels[-1] = -100  # Qwen scores the turn terminator but masks the following newline.
        row[f"{side}_labels"] = labels
    if row["chosen_labels"] == row["rejected_labels"]:
        raise ValueError("The two answers are identical")
    return row


class QwenORPOTrainer(ORPOTrainer):
    def _update_auto_batch_size(self, batch_size):
        print(f"Trying batch {batch_size} at step {self.state.global_step}", flush=True)
        if self.state.global_step:
            raise RuntimeError(
                "Memory ran out after an update. Restart with a smaller initial batch."
            )
        super()._update_auto_batch_size(batch_size)

    def _clip_grad_norm(self, model):
        # Single GPU, BF16. Refuse an invalid update before AdamW changes the weights.
        return torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            self.args.max_grad_norm,
            error_if_nonfinite=True,
        )

    @staticmethod
    def tokenize_row(row):
        # Keep Qwen’s native token boundaries and its single end-of-turn token.
        return row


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


def helpful_data():
    path = hf_hub_download(
        "Anthropic/hh-rlhf",
        "helpful-base/train.jsonl.gz",
        repo_type="dataset",
        revision=HH_REVISION,
        token=False,
    )
    return load_dataset("json", data_files=path, split="train")


def training_pairs(tokenizer, data):
    # Frozen source rows from the audited split. The example needs no parent repository.
    # fmt: off
    orpo_ids = [
        31165, 8543, 33950, 25973, 19397, 11507, 27701, 6957, 15464, 10486, 25021, 43062, 39881,
        26001, 24532, 35931, 36689, 20579, 11226, 3560, 34894, 33913, 16408, 38604, 20751, 34707,
        36905, 23788, 24806, 23966, 17868, 40285, 10319, 21526, 6824, 24943, 39799, 10670, 25102,
        39440, 19776, 13565, 14312, 39021, 21294, 6688, 42752, 42055, 16113, 39058, 38256, 26056,
        38373, 35030, 39671, 41329, 36778, 18017, 12477, 34014, 25717, 32331, 42478, 10836, 8563,
        35455, 5813, 12484, 15836, 43157, 16811, 20390, 43145, 25772, 29646, 3959, 17628, 1360,
        29314, 29235, 38778, 10884, 1305, 38211, 42742, 33355, 32978, 25960, 41561, 37202, 29682,
        25760, 28755, 1941, 22046, 19272, 13147, 13990, 26668, 38323, 32913, 29732
    ]
    hh_ids = [
        42320, 40905, 37258, 42575, 17844, 20778, 1238, 15708, 10937, 15395, 27036, 10371, 37196,
        5911, 27414, 28515, 38921, 20961, 7466, 36604, 11338, 1873, 11137, 34097, 6937, 13097
    ]
    # fmt: on
    hh = helpful_data()
    pairs = [data[i] for i in orpo_ids]
    pairs.extend({s: parse_dialogue(hh[i][s]) for s in ("chosen", "rejected")} for i in hh_ids)
    rows = [encode_pair(tokenizer, pair) for pair in pairs]
    if any(row is None for row in rows):
        raise ValueError("A pinned row exceeds the token limits")
    rows.sort(
        key=lambda r: max(len(r["chosen_input_ids"]), len(r["rejected_input_ids"])), reverse=True
    )
    return Dataset.from_list(rows)


def main():
    set_seed(42)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("Make exactly one FP8-capable CUDA GPU visible")
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    tokenizer, data = load_inputs()
    train = training_pairs(tokenizer, data)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        MODEL,
        revision=MODEL_REVISION,
        token=False,
        dtype=torch.bfloat16,
        device_map={"": 0},
        experts_implementation="grouped_mm",
        attn_implementation="eager",
    )
    trainer = QwenORPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train,
        peft_config=LoraConfig(
            task_type="CAUSAL_LM",
            revision=MODEL_REVISION,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=r".*\.layers\.\d+\.(self_attn\.[qkvo]_proj|linear_attn\.(in_proj_qkv|out_proj))",
        ),
        args=ORPOConfig(
            output_dir="outputs",
            seed=42,
            per_device_train_batch_size=8,
            auto_find_batch_size=True,
            train_sampling_strategy="sequential",
            learning_rate=2e-6,
            max_length=MAX_LENGTH,
            beta=0.1,
            disable_dropout=False,
            bf16=True,
            activation_checkpointing=True,
            optim="adamw_torch",
            remove_unused_columns=False,
            logging_nan_inf_filter=False,
            save_strategy="no",
            report_to="none",
            num_train_epochs=1,
            gradient_accumulation_steps=4,
            warmup_steps=1,
            lr_scheduler_type="linear",
            logging_steps=1,
        ),
    )
    result = trainer.train()
    if not math.isfinite(result.training_loss):
        raise RuntimeError("Training returned a nonfinite loss")
    print(f"Trained 128 pairs with a per-device batch size of {trainer.state.train_batch_size}")
    trainer.model.save_pretrained("outputs/adapter", save_embedding_layers=False)


if __name__ == "__main__":
    main()
