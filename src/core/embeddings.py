"""Embedding layers (JAX-based)"""

import jax
import jax.numpy as jnp
from flax import linen as nn
import math
from config import CONFIG


class TokenEmbedding(nn.Module):
    """Token embedding layer using JAX (built into PrajapattAIModel)"""
    vocab_size: int
    hidden_dim: int
    padding_idx: int = 0
    
    @nn.compact
    def __call__(self, input_ids: jnp.ndarray) -> jnp.ndarray:
        """
        Args:
            input_ids: (batch_size, seq_len)
        Returns:
            embeddings: (batch_size, seq_len, hidden_dim)
        """
        # Note: Full embedding is handled in PrajapattAIModel
        # This is kept for backward compatibility only
        x = nn.Embed(num_embeddings=self.vocab_size, features=self.hidden_dim)(input_ids)
        return x * math.sqrt(self.hidden_dim)


class PositionalEmbedding(nn.Module):
    """Positional embedding layer using JAX (built into PrajapattAIModel)"""
    max_seq_len: int
    hidden_dim: int
    dropout: float = 0.1
    
    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        """
        Args:
            x: (batch_size, seq_len, hidden_dim)
        Returns:
            embeddings with positional encoding: (batch_size, seq_len, hidden_dim)
        """
        # Note: Positional embeddings are handled in PrajapattAIModel
        # This is kept for backward compatibility only
        return x


class EmbeddingLayer(nn.Module):
    """Combined token + positional embeddings using JAX"""
    vocab_size: int
    hidden_dim: int
    max_seq_len: int
    dropout: float = 0.1
    
    @nn.compact
    def __call__(self, input_ids: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        """
        Args:
            input_ids: (batch_size, seq_len)
        Returns:
            embeddings: (batch_size, seq_len, hidden_dim)
        """
        # Token embeddings
        x = nn.Embed(num_embeddings=self.vocab_size, features=self.hidden_dim)(input_ids)
        x = x * math.sqrt(self.hidden_dim)
        
        # Positional embeddings
        positions = jnp.arange(x.shape[1])
        pos_embed = nn.Embed(num_embeddings=self.max_seq_len, features=self.hidden_dim)(positions)
        x = x + pos_embed
        
        if training:
            x = nn.Dropout(rate=self.dropout)(x, deterministic=False)
        
        return x

        pe = torch.zeros(max_seq_len, hidden_dim)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2, dtype=torch.float) * 
            (-math.log(10000.0) / hidden_dim)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        if hidden_dim % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, hidden_dim)
        Returns:
            x + positional_embedding
        """
        seq_len = x.shape[1]
        pe = self.pe[:, :seq_len, :]
        return self.dropout(x + pe)


class EmbeddingLayer(nn.Module):
    """Combined token + positional embedding"""
    def __init__(self, vocab_size: int, hidden_dim: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, hidden_dim)
        self.positional_embedding = PositionalEmbedding(max_seq_len, hidden_dim, dropout)
        
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch_size, seq_len)
        Returns:
            embeddings: (batch_size, seq_len, hidden_dim)
        """
        x = self.token_embedding(input_ids)
        x = self.positional_embedding(x)
        return x
