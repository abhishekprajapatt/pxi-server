from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp

from app.src.agent.jax_reasoner import _generation_budget
from app.src.core.model import PrajapattAIModel
from training.train import _extract_text


class JaxModelTests(unittest.TestCase):
    def test_training_prefers_question_and_answer_over_flat_text(self) -> None:
        self.assertEqual(
            _extract_text(
                {
                    "question": "What is AI?",
                    "answer": "Computer systems doing intelligent tasks.",
                    "text": "What is AI? Computer systems doing intelligent tasks.",
                }
            ),
            "User: What is AI?\nAssistant: Computer systems doing intelligent tasks.",
        )

    def test_training_accepts_text_only_records(self) -> None:
        self.assertEqual(
            _extract_text({"text": "A standalone document."}),
            "A standalone document.",
        )

    def test_generation_budget_preserves_prompt_room(self) -> None:
        self.assertEqual(_generation_budget(128, 512), (64, 64))
        self.assertEqual(_generation_budget(1024, 128), (896, 128))

    def test_generation_budget_rejects_invalid_limits(self) -> None:
        with self.assertRaises(ValueError):
            _generation_budget(1, 1)
        with self.assertRaises(ValueError):
            _generation_budget(128, 0)

    def test_small_causal_model_returns_expected_logits_shape(self) -> None:
        model = PrajapattAIModel(
            config={
                "vocab_size": 32,
                "hidden_dim": 8,
                "num_layers": 1,
                "num_heads": 2,
                "ff_dim": 16,
                "max_seq_len": 8,
                "dropout": 0.0,
            }
        )
        input_ids = jnp.ones((1, 4), dtype=jnp.int32)
        variables = model.init(jax.random.PRNGKey(0), input_ids, training=False)

        output = model.apply(variables, input_ids, training=False)

        self.assertEqual(output["logits"].shape, (1, 4, 32))

    def test_causal_mask_prevents_future_tokens_affecting_prefix_logits(self) -> None:
        model = PrajapattAIModel(
            config={
                "vocab_size": 32,
                "hidden_dim": 8,
                "num_layers": 1,
                "num_heads": 2,
                "ff_dim": 16,
                "max_seq_len": 8,
                "dropout": 0.0,
            }
        )
        first = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)
        changed_future = jnp.array([[1, 2, 7, 8]], dtype=jnp.int32)
        variables = model.init(jax.random.PRNGKey(0), first, training=False)

        first_logits = model.apply(variables, first, training=False)["logits"]
        changed_logits = model.apply(
            variables,
            changed_future,
            training=False,
        )["logits"]

        self.assertTrue(jnp.allclose(first_logits[:, :2], changed_logits[:, :2]))


if __name__ == "__main__":
    unittest.main()
