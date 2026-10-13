import jax
import jax.numpy as jnp
from flax import linen as nn
import math
from pathlib import Path
from typing import Any, Dict


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention using JAX/Flax"""
    hidden_dim: int
    num_heads: int
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x, attn_mask=None, training: bool = False):
        """
        Args:
            x: (batch_size, seq_len, hidden_dim)
            attn_mask: optional attention mask
            training: whether in training mode
        """
        batch_size, seq_len, hidden_dim = x.shape
        head_dim = self.hidden_dim // self.num_heads
        
        # Project to Q, K, V
        Q = nn.Dense(self.hidden_dim)(x)  # (batch, seq, hidden)
        K = nn.Dense(self.hidden_dim)(x)
        V = nn.Dense(self.hidden_dim)(x)
        
        # Reshape for multi-head
        Q = Q.reshape(batch_size, seq_len, self.num_heads, head_dim).transpose(0, 2, 1, 3)
        K = K.reshape(batch_size, seq_len, self.num_heads, head_dim).transpose(0, 2, 1, 3)
        V = V.reshape(batch_size, seq_len, self.num_heads, head_dim).transpose(0, 2, 1, 3)
        
        # Attention scores
        scores = jnp.matmul(Q, K.transpose(0, 1, 3, 2)) / math.sqrt(head_dim)
        
        # Apply mask if provided
        if attn_mask is not None:
            scores = scores + (attn_mask * -1e9)
        
        # Softmax
        attn_weights = nn.softmax(scores, axis=-1)
        
        # Dropout
        if training:
            attn_weights = nn.Dropout(rate=self.dropout_rate, deterministic=False)(attn_weights)
        
        # Apply to values
        context = jnp.matmul(attn_weights, V)  # (batch, heads, seq, head_dim)
        
        # Reshape back
        context = context.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.hidden_dim)
        
        # Final projection
        output = nn.Dense(self.hidden_dim)(context)
        
        return output


class TransformerBlock(nn.Module):
    """Transformer block using JAX/Flax"""
    hidden_dim: int
    num_heads: int
    ff_dim: int
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, x, attn_mask=None, training: bool = False):
        """
        Args:
            x: (batch_size, seq_len, hidden_dim)
            attn_mask: optional attention mask
            training: whether in training mode
        """
        # Pre-norm architecture
        
        # Self-attention block
        x_norm = nn.LayerNorm()(x)
        attn_output = MultiHeadAttention(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate
        )(x_norm, attn_mask, training)
        
        if training:
            attn_output = nn.Dropout(rate=self.dropout_rate)(attn_output, deterministic=False)
        
        x = x + attn_output
        
        # Feed-forward block
        ff_norm = nn.LayerNorm()(x)
        ff_output = nn.Dense(self.ff_dim)(ff_norm)
        ff_output = nn.gelu(ff_output)
        
        if training:
            ff_output = nn.Dropout(rate=self.dropout_rate)(ff_output, deterministic=False)
        
        ff_output = nn.Dense(self.hidden_dim)(ff_output)
        
        if training:
            ff_output = nn.Dropout(rate=self.dropout_rate)(ff_output, deterministic=False)
        
        x = x + ff_output
        
        return x


class PrajapattAIModel(nn.Module):
    """Prajapatt AI - Variable parameter transformer model (JAX/Flax)"""
    config: Dict

    @nn.compact
    def __call__(self, input_ids, attn_mask=None, training: bool = False, return_hidden_states: bool = False):
        """
        Args:
            input_ids: (batch_size, seq_len) token IDs
            attn_mask: optional attention mask
            training: whether in training mode
            return_hidden_states: whether to return intermediate states
        Returns:
            dict with 'logits' and optionally 'hidden_states'
        """
        config = self.config
        vocab_size = config["vocab_size"]
        hidden_dim = config["hidden_dim"]
        num_layers = config["num_layers"]
        num_heads = config["num_heads"]
        ff_dim = config["ff_dim"]
        max_seq_len = config["max_seq_len"]
        dropout_rate = config.get("dropout", 0.1)
        
        # Token embeddings
        x = nn.Embed(num_embeddings=vocab_size, features=hidden_dim)(input_ids)

        if attn_mask is None:
            attn_mask = jnp.triu(
                jnp.ones((x.shape[1], x.shape[1]), dtype=jnp.float32),
                k=1,
            )
        
        # Positional embeddings
        positions = jnp.arange(x.shape[1])
        pos_embed = nn.Embed(num_embeddings=max_seq_len, features=hidden_dim)(positions)
        x = x + pos_embed
        
        if training:
            x = nn.Dropout(rate=dropout_rate)(x, deterministic=False)
        
        all_hidden_states = [x] if return_hidden_states else None
        
        # Transformer blocks
        for i in range(num_layers):
            x = TransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                ff_dim=ff_dim,
                dropout_rate=dropout_rate
            )(x, attn_mask, training)
            
            if return_hidden_states:
                all_hidden_states.append(x)
        
        # Final layer norm
        x = nn.LayerNorm()(x)
        
        # LM head
        logits = nn.Dense(vocab_size, use_bias=False)(x)
        
        result = {"logits": logits}
        if return_hidden_states:
            result["hidden_states"] = all_hidden_states
        
        return result


class PrajapattAI:
    """High-level text interface backed only by a trained Prajapatt checkpoint."""

    def __init__(
        self,
        server_root: str | Path | None = None,
        model_id: str | None = None,
        *,
        max_new_tokens: int = 128,
        max_context_tokens: int = 2048,
        temperature: float = 0.8,
        top_p: float = 0.9,
        seed: int = 0,
    ) -> None:
        from app.src.agent.jax_reasoner import JaxCheckpointReasoner

        root = Path(server_root) if server_root else Path(__file__).resolve().parents[2]
        self.reasoner = JaxCheckpointReasoner(
            server_root=root,
            model_id=model_id,
            max_new_tokens=max_new_tokens,
            max_context_tokens=max_context_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        self.model = self.reasoner.model
        self.params = self.reasoner.variables
        self.config = self.reasoner.config
        self.weights_loaded = True

    @staticmethod
    def count_params(params: Any) -> int:
        return sum(
            int(leaf.size)
            for leaf in jax.tree_util.tree_leaves(params)
            if hasattr(leaf, "size")
        )

    def text(self, prompt: str) -> str:
        from app.src.agent.runtime import ConversationMessage

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        decision = self.reasoner.decide(
            prompt=prompt,
            conversation=(ConversationMessage(role="user", content=prompt),),
            memories=(),
            tools=(),
        )
        if decision.reply is None:
            raise RuntimeError("The Prajapatt model did not return a text reply.")
        return decision.reply

    def vision(self, image_path: str) -> str:
        raise NotImplementedError("No Prajapatt vision model is available yet.")

    def listen(self, audio_path: str) -> str:
        raise NotImplementedError("No Prajapatt audio model is available yet.")

    def read_file(self, file_path: str) -> str:
        raise NotImplementedError(
            "File understanding requires a trained Prajapatt language model and is not implemented."
        )

    def info(self) -> Dict[str, Any]:
        return {
            "name": "Prajapatt",
            "status": "trained_checkpoint_loaded",
            "framework": "JAX + Flax",
            "parameters": self.count_params(self.params),
            "vocab_size": self.config["vocab_size"],
            "hidden_dim": self.config["hidden_dim"],
            "num_layers": self.config["num_layers"],
            "max_seq_len": self.config["max_seq_len"],
        }
