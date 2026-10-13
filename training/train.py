#!/usr/bin/env python3
"""Train a PXI JAX language-model release on an explicitly enabled hosted GPU."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import train_state
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from config import CONFIG
from model_store import ModelStoreError, publish_model_release
from app.src.core.model import PrajapattAIModel


ROOT = Path(__file__).resolve().parents[1]
MODEL_OUTPUT_DIR = Path(__file__).resolve().parent / "models" / "releases"
REGISTRY_PATH = Path(__file__).resolve().parent / "models" / "training_registry.json"
SPECIAL_TOKENS = ["[UNK]", "[PAD]", "[BOS]", "[EOS]"]
MIN_BYTE_BPE_VOCAB_SIZE = len(pre_tokenizers.ByteLevel.alphabet()) + len(
    SPECIAL_TOKENS
)


def _extract_text(record: Any) -> str | None:
    if not isinstance(record, dict):
        return None
    question = record.get("question", record.get("q"))
    answer = record.get("answer", record.get("a"))
    if isinstance(question, str) and isinstance(answer, str):
        question = question.strip()
        answer = answer.strip()
        if question and answer:
            return f"User: {question}\nAssistant: {answer}"
    if isinstance(record.get("text"), str):
        text = record["text"].strip()
        return text or None
    return None


def load_corpus(data_path: Path) -> list[str]:
    """Load plain-text, JSON, and JSONL training examples from a file or folder."""
    if not data_path.exists():
        raise FileNotFoundError(f"Training data path does not exist: {data_path}")

    files = (
        [data_path]
        if data_path.is_file()
        else sorted(
            path
            for path in data_path.rglob("*")
            if path.is_file() and path.suffix.lower() in {".txt", ".json", ".jsonl"}
        )
    )
    documents: list[str] = []

    for path in files:
        suffix = path.suffix.lower()
        if suffix == ".txt":
            documents.extend(
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            continue

        with path.open("r", encoding="utf-8") as source:
            records: list[Any] = []
            if suffix == ".jsonl":
                for line_number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"Invalid JSON in {path} at line {line_number}: {error}"
                        ) from error
            else:
                payload = json.load(source)
                records = payload if isinstance(payload, list) else [payload]

        documents.extend(
            text
            for item in records
            if (text := _extract_text(item)) is not None and text
        )

    if len(documents) < 2:
        raise ValueError(
            "Training requires at least two text examples. Provide .txt, .json, "
            "or .jsonl data with text or question/answer fields."
        )
    return documents


def train_tokenizer(texts: list[str], vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def encode_documents(tokenizer: Tokenizer, texts: list[str]) -> np.ndarray:
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id is None:
        raise ValueError("Tokenizer did not create the required [EOS] token.")
    encoded = [
        token_id
        for text in texts
        for token_id in (*tokenizer.encode(text).ids, eos_id)
    ]
    return np.asarray(encoded, dtype=np.int32)


def make_windows(tokens: np.ndarray, sequence_length: int) -> np.ndarray:
    window_size = sequence_length + 1
    count = len(tokens) // window_size
    if count == 0:
        return np.empty((0, window_size), dtype=np.int32)
    return tokens[: count * window_size].reshape(count, window_size)


def calculate_loss(
    model: PrajapattAIModel,
    params: Any,
    batches: np.ndarray,
    batch_size: int,
) -> float:
    if len(batches) == 0:
        raise ValueError("Not enough validation tokens for one sequence batch.")
    losses = []
    for start in range(0, len(batches), batch_size):
        batch = batches[start : start + batch_size]
        inputs = jnp.asarray(batch[:, :-1])
        targets = jnp.asarray(batch[:, 1:])
        logits = model.apply(params, inputs, training=False)["logits"]
        loss = optax.softmax_cross_entropy_with_integer_labels(
            logits, targets
        ).mean()
        losses.append(float(loss))
    return sum(losses) / len(losses)


def save_release(
    *,
    name: str,
    model_config: dict[str, Any],
    tokenizer: Tokenizer,
    params: Any,
    metadata: dict[str, Any],
) -> Path:
    from flax import serialization

    safe_name = re.sub(r"[^a-zA-Z0-9-]+", "-", name.strip()).strip("-").lower()
    if not safe_name:
        raise ValueError("Model name must contain letters or numbers.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    release_id = f"{safe_name}-{timestamp}"
    release_dir = MODEL_OUTPUT_DIR / release_id
    staging_dir = MODEL_OUTPUT_DIR / f".{release_id}.staging"
    staging_dir.mkdir(parents=True, exist_ok=False)
    tokenizer.save(str(staging_dir / "tokenizer.json"))
    (staging_dir / "config.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )
    (staging_dir / "model.msgpack").write_bytes(serialization.to_bytes(params))
    (staging_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    staging_dir.replace(release_dir)

    registry = {"models": [], "current_model": None}
    if REGISTRY_PATH.exists():
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    registry.setdefault("models", []).append(
        {
            "id": release_id,
            "name": name,
            "path": str(release_dir.relative_to(ROOT)),
            "created_at": timestamp,
            "status": "trained",
            "metadata": metadata,
        }
    )
    registry["current_model"] = release_id
    temporary_path = REGISTRY_PATH.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    os.replace(temporary_path, REGISTRY_PATH)
    return release_dir


def train(args: argparse.Namespace) -> Path:
    if os.environ.get("PRAJAPATT_HOSTED_TRAINING") != "1":
        raise RuntimeError(
            "Training is disabled unless PRAJAPATT_HOSTED_TRAINING=1 is set "
            "inside the hosted training job."
        )
    if jax.default_backend() != "gpu":
        raise RuntimeError(
            "PXI training requires a hosted GPU. CPU training is disabled."
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    key = jax.random.PRNGKey(args.seed)

    texts = load_corpus(Path(args.data).resolve())
    random.Random(args.seed).shuffle(texts)
    validation_count = max(1, int(len(texts) * args.validation_split))
    validation_texts = texts[:validation_count]
    training_texts = texts[validation_count:]

    tokenizer = train_tokenizer(training_texts, args.vocab_size)
    actual_vocab_size = tokenizer.get_vocab_size()
    if actual_vocab_size != args.vocab_size:
        raise ValueError(
            f"The curated corpus produced a vocabulary of {actual_vocab_size:,}, "
            f"but this architecture requires {args.vocab_size:,} tokens to meet "
            "its parameter target. Add suitable training text or select a "
            "different explicitly sized architecture."
        )
    training_tokens = encode_documents(tokenizer, training_texts)
    validation_tokens = encode_documents(tokenizer, validation_texts)
    min_tokens = args.sequence_length + 1
    if len(training_tokens) < min_tokens or len(validation_tokens) < min_tokens:
        raise ValueError(
            "The corpus is too small for the selected sequence length and "
            "validation split. Add more real training data or reduce "
            "--sequence-length and --validation-split."
        )

    training_windows = make_windows(training_tokens, args.sequence_length)
    validation_windows = make_windows(validation_tokens, args.sequence_length)
    if not len(training_windows) or not len(validation_windows):
        raise ValueError(
            "The corpus must provide at least one full training and validation "
            "sequence. Tiny demo data cannot produce a useful language model."
        )

    model_config = {
        "vocab_size": tokenizer.get_vocab_size(),
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "ff_dim": args.ff_dim,
        "max_seq_len": args.sequence_length,
        "dropout": args.dropout,
    }
    model = PrajapattAIModel(config=model_config)
    key, init_key = jax.random.split(key)
    params = model.init(
        init_key,
        jnp.ones((1, args.sequence_length), dtype=jnp.int32),
        training=False,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(args.learning_rate, weight_decay=args.weight_decay),
    )
    state = train_state.TrainState.create(
        apply_fn=model.apply, params=params, tx=optimizer
    )
    initial_validation_loss = calculate_loss(
        model,
        state.params,
        validation_windows,
        args.batch_size,
    )
    if not math.isfinite(initial_validation_loss):
        raise FloatingPointError(
            "Initial validation produced a non-finite loss; no model release was saved."
        )
    best_validation_loss = initial_validation_loss
    best_epoch = 0
    best_params = state.params
    final_train_loss = float("nan")
    final_validation_loss = initial_validation_loss

    @jax.jit
    def train_step(
        current_state: train_state.TrainState,
        inputs: jax.Array,
        targets: jax.Array,
        dropout_key: jax.Array,
    ) -> tuple[train_state.TrainState, jax.Array]:
        def loss_fn(current_params: Any) -> jax.Array:
            logits = current_state.apply_fn(
                current_params,
                inputs,
                training=True,
                rngs={"dropout": dropout_key},
            )["logits"]
            return optax.softmax_cross_entropy_with_integer_labels(
                logits, targets
            ).mean()

        loss, gradients = jax.value_and_grad(loss_fn)(current_state.params)
        return current_state.apply_gradients(grads=gradients), loss

    print(
        f"Training {args.name}: {len(training_tokens):,} train tokens, "
        f"{len(validation_tokens):,} validation tokens, "
        f"{len(training_windows):,} train sequences, "
        f"vocabulary {model_config['vocab_size']:,}"
    )
    for epoch in range(args.epochs):
        order = np.random.permutation(len(training_windows))
        epoch_losses: list[float] = []
        for start in range(0, len(order), args.batch_size):
            selected = training_windows[order[start : start + args.batch_size]]
            batch = jnp.asarray(selected)
            key, dropout_key = jax.random.split(key)
            state, loss = train_step(
                state, batch[:, :-1], batch[:, 1:], dropout_key
            )
            loss_value = float(loss)
            if not math.isfinite(loss_value):
                raise FloatingPointError(
                    "Training produced a non-finite loss; no model release was saved."
                )
            epoch_losses.append(loss_value)

        if not epoch_losses:
            raise ValueError(
                "Training data produced no batches. Add data or lower "
                "--batch-size."
            )
        validation_loss = calculate_loss(
            model, state.params, validation_windows, args.batch_size
        )
        if not math.isfinite(validation_loss):
            raise FloatingPointError(
                "Validation produced a non-finite loss; no model release was saved."
            )
        final_train_loss = sum(epoch_losses) / len(epoch_losses)
        final_validation_loss = validation_loss
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch + 1
            best_params = state.params
        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"train_loss={final_train_loss:.4f}, "
            f"validation_loss={validation_loss:.4f}, "
            f"perplexity={math.exp(min(validation_loss, 20)):.2f}"
        )

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "epochs": args.epochs,
        "training_examples": len(training_texts),
        "validation_examples": len(validation_texts),
        "training_tokens": int(len(training_tokens)),
        "validation_tokens": int(len(validation_tokens)),
        "initial_validation_loss": initial_validation_loss,
        "best_validation_loss": best_validation_loss,
        "final_train_loss": final_train_loss,
        "final_validation_loss": final_validation_loss,
        "best_epoch": best_epoch,
        "parameters": int(
            sum(np.asarray(leaf).size for leaf in jax.tree_util.tree_leaves(best_params))
        ),
        "device": str(jax.devices()[0]),
        "seed": args.seed,
    }
    release_dir = save_release(
        name=args.name,
        model_config=model_config,
        tokenizer=tokenizer,
        params=best_params,
        metadata=metadata,
    )
    print(f"Saved model release: {release_dir}")
    release_id = publish_model_release(release_dir)
    print(f"Published and activated model release: {release_id}")
    return release_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a new Prajapatt model release from your own corpus."
    )
    parser.add_argument("--name", default="PXI-800M", help="Release display name")
    parser.add_argument(
        "--data",
        required=True,
        help="Curated text/JSON/JSONL corpus on the hosted GPU machine.",
    )
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--sequence-length", type=int, default=CONFIG["seq_len"])
    parser.add_argument("--vocab-size", type=int, default=CONFIG["vocab_size"])
    parser.add_argument("--hidden-dim", type=int, default=CONFIG["hidden_dim"])
    parser.add_argument("--num-layers", type=int, default=CONFIG["num_layers"])
    parser.add_argument("--num-heads", type=int, default=CONFIG["num_heads"])
    parser.add_argument("--ff-dim", type=int, default=CONFIG["ff_dim"])
    parser.add_argument("--dropout", type=float, default=CONFIG["dropout"])
    parser.add_argument("--learning-rate", type=float, default=CONFIG["learning_rate"])
    parser.add_argument("--weight-decay", type=float, default=CONFIG["weight_decay"])
    parser.add_argument("--validation-split", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    if (
        args.sequence_length < 2
        or args.vocab_size < MIN_BYTE_BPE_VOCAB_SIZE
    ):
        parser.error("Sequence length or vocabulary size is invalid.")
    if args.hidden_dim < 1 or args.num_heads < 1 or args.hidden_dim % args.num_heads:
        parser.error("--hidden-dim must be divisible by --num-heads.")
    if args.ff_dim < 1 or args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("--ff-dim and --learning-rate must be positive; weight decay cannot be negative.")
    if not 0 < args.validation_split < 0.5:
        parser.error("--validation-split must be greater than 0 and below 0.5.")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in the range [0, 1).")
    return args


if __name__ == "__main__":
    try:
        train(parse_args())
    except (
        FileNotFoundError,
        ModelStoreError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        print(f"Training setup failed: {error}", file=sys.stderr)
        sys.exit(2)
