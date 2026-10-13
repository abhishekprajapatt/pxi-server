"""Fine-tune an openly licensed causal model with QLoRA on a hosted CUDA GPU."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "models" / "adapters"


def load_examples(data_path: Path) -> list[dict[str, Any]]:
    if not data_path.exists():
        raise FileNotFoundError(f"Training data path does not exist: {data_path}")
    files = (
        [data_path]
        if data_path.is_file()
        else sorted(
            path
            for path in data_path.rglob("*")
            if path.is_file() and path.suffix.lower() in {".json", ".jsonl"}
        )
    )
    examples: list[dict[str, Any]] = []
    for path in files:
        with path.open("r", encoding="utf-8") as source:
            if path.suffix.lower() == ".jsonl":
                records = (
                    json.loads(line) for line in source if line.strip()
                )
            else:
                payload = json.load(source)
                records = iter(payload if isinstance(payload, list) else [payload])
            for record in records:
                example = _to_chat_example(record)
                if example is not None:
                    examples.append(example)
    if len(examples) < 2:
        raise ValueError(
            "QLoRA needs at least two usable examples. Provide JSON/JSONL "
            "records with question/answer, prompt/response, or messages fields."
        )
    return examples


def _to_chat_example(record: Any) -> dict[str, Any] | None:
    if not isinstance(record, dict):
        return None

    messages = record.get("messages")
    if isinstance(messages, list):
        normalized = []
        for message in messages:
            if not isinstance(message, dict):
                return None
            role = message.get("role")
            content = message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(
                content, str
            ):
                return None
            if content.strip():
                normalized.append({"role": role, "content": content.strip()})
        if (
            normalized
            and normalized[-1]["role"] == "assistant"
            and any(message["role"] == "user" for message in normalized)
        ):
            return {"messages": normalized}
        return None

    prompt = record.get("prompt", record.get("question", record.get("q")))
    response = record.get("response", record.get("answer", record.get("a")))
    if isinstance(prompt, str) and isinstance(response, str):
        prompt = prompt.strip()
        response = response.strip()
        if prompt and response:
            return {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ]
            }

    text = record.get("text")
    if isinstance(text, str) and text.strip():
        return {
            "messages": [
                {
                    "role": "user",
                    "content": "Continue this text naturally and accurately.",
                },
                {"role": "assistant", "content": text.strip()},
            ]
        }
    return None


class EncodedChatDataset:
    def __init__(
        self,
        examples: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int,
    ) -> None:
        self.rows: list[dict[str, list[int]]] = []
        for example in examples:
            text = tokenizer.apply_chat_template(
                example["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
            encoded = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            if len(encoded["input_ids"]) > 1:
                self.rows.append({"input_ids": encoded["input_ids"]})
        if not self.rows:
            raise ValueError(
                "No examples produced usable token sequences."
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.rows[index]


class CausalChatCollator:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


def train(args: argparse.Namespace) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    if os.environ.get("PRAJAPATT_HOSTED_TRAINING") != "1":
        raise RuntimeError(
            "Training is disabled unless PRAJAPATT_HOSTED_TRAINING=1 is set "
            "inside the hosted training job."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA training requires a CUDA GPU. Run this script only on your "
            "hosted Linux GPU instance; CPU/laptop training is disabled."
        )
    if args.max_length < 128 or args.max_length > 8192:
        raise ValueError("--max-length must be between 128 and 8192.")
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation < 1:
        raise ValueError("Epochs, batch size, and gradient accumulation must be positive.")
    if args.lora_rank < 1 or args.lora_alpha < 1:
        raise ValueError("LoRA rank and alpha must be positive.")
    if not 0 <= args.lora_dropout < 1 or args.learning_rate <= 0:
        raise ValueError("LoRA dropout or learning rate is outside its valid range.")
    if not 0 < args.validation_split < 0.5:
        raise ValueError("--validation-split must be greater than 0 and below 0.5.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", args.name):
        raise ValueError(
            "--name must be a simple identifier containing only letters, "
            "numbers, dots, underscores, or hyphens."
        )

    examples = load_examples(Path(args.data).resolve())
    random.Random(args.seed).shuffle(examples)
    validation_count = max(1, int(len(examples) * args.validation_split))
    validation_examples = examples[:validation_count]
    training_examples = examples[validation_count:]
    if not training_examples:
        raise ValueError("The training split is empty; add more examples.")

    output_dir = Path(args.output).resolve() / args.name
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output already contains a previous run: {output_dir}. "
            "Choose a new --name to preserve the existing adapter."
        )

    compute_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    train_dataset = EncodedChatDataset(
        training_examples,
        tokenizer,
        args.max_length,
    )
    eval_dataset = EncodedChatDataset(
        validation_examples,
        tokenizer,
        args.max_length,
    )
    training_arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=compute_dtype == torch.float16,
        bf16=compute_dtype == torch.bfloat16,
        optim="paged_adamw_8bit",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=CausalChatCollator(tokenizer),
    )
    trainer.train()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    metadata = {
        "name": args.name,
        "base_model": args.base_model,
        "method": "QLoRA",
        "quantization": "4-bit NF4 with double quantization",
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "max_length": args.max_length,
        "epochs": args.epochs,
        "training_examples": len(train_dataset),
        "validation_examples": len(eval_dataset),
        "evaluation": trainer.evaluate(),
        "gpu": torch.cuda.get_device_name(0),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "prajapatt_training_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tune a base instruction model on a hosted CUDA GPU."
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Open-weight base model ID or hosted-machine model path.",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Curated JSON/JSONL dataset stored on the hosted GPU machine.",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--name", default="prajapatt-qlora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--validation-split", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    try:
        saved_path = train(parse_args())
    except (
        FileNotFoundError,
        FileExistsError,
        ValueError,
        RuntimeError,
        json.JSONDecodeError,
    ) as error:
        raise SystemExit(f"Hosted QLoRA training failed: {error}") from error
    print(f"Saved Prajapatt QLoRA adapter: {saved_path}")
