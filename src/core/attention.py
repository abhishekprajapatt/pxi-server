"""Attention mechanisms (JAX-based)"""

import jax
import jax.numpy as jnp
from flax import linen as nn
import math
from typing import Optional, Tuple
from config import CONFIG


class FlashAttention(nn.Module):
    """Fast attention mechanism using JAX (built into TransformerBlock)"""
    hidden_dim: int
    num_heads: int = None
    dropout: float = 0.1
    
    def setup(self):
        if self.num_heads is None:
            self.num_heads = CONFIG['num_heads']
        self.head_dim = self.hidden_dim // self.num_heads
        assert self.hidden_dim % self.num_heads == 0, "hidden_dim must be divisible by num_heads"
    
    @nn.compact
    def __call__(self, x: jnp.ndarray, attn_mask: Optional[jnp.ndarray] = None, training: bool = False):
        """
        Args:
            x: (batch_size, seq_len, hidden_dim)
            attn_mask: optional attention mask
        Returns:
            output: (batch_size, seq_len, hidden_dim)
        
        Note: Full attention implementation is in TransformerBlock in model.py
        This is kept for backward compatibility only
        """
        pass


class StandardAttention(nn.Module):
    """Standard attention (alias for FlashAttention in JAX)"""
    hidden_dim: int
    num_heads: int = None
    
    @nn.compact
    def __call__(self, x: jnp.ndarray, attn_mask: Optional[jnp.ndarray] = None, training: bool = False):
        """Standard attention mechanism"""
        pass

        
        # Linear projections
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention scores
        scores = (q @ k.transpose(-2, -1)) * self.scale  # (batch, heads, seq_len, seq_len)
        
        # Apply mask if provided
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float('-inf'))
        
        # Softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = attn_weights @ v  # (batch, heads, seq_len, head_dim)
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, hidden_dim)
        
        # Final projection
        output = self.proj(attn_output)
        return output


class StandardAttention(nn.Module):
    """Standard multi-head attention"""
    def __init__(self, hidden_dim: int, num_heads: int = None, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads or CONFIG['num_heads']
        self.head_dim = hidden_dim // num_heads
        
        assert hidden_dim % num_heads == 0
        
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
        
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (batch_size, seq_len, hidden_dim)
            key: (batch_size, seq_len, hidden_dim)
            value: (batch_size, seq_len, hidden_dim)
            attn_mask: attention mask
        Returns:
            output: (batch_size, seq_len, hidden_dim)
            attn_weights: (batch_size, num_heads, seq_len, seq_len)
        """
        batch_size = query.shape[0]
        
        # Project Q, K, V
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)
        
        # Reshape for multi-head attention
        q = q.reshape(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores
        scores = (q @ k.transpose(-2, -1)) * self.scale
        
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, float('-inf'))
        
        # Attention weights
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply to values
        attn_output = attn_weights @ v
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, -1, self.hidden_dim)
        
        # Output projection
        output = self.out_proj(attn_output)
        
        return output, attn_weights
