"""Core model components"""

from .model import PrajapattAI, PrajapattAIModel
from .attention import FlashAttention, StandardAttention
from .embeddings import TokenEmbedding, PositionalEmbedding

# Backward compatibility aliases
MiniAI = PrajapattAI
MiniAIModel = PrajapattAIModel

__all__ = [
    "PrajapattAI",
    "PrajapattAIModel",
    "MiniAI",  # Deprecated: use PrajapattAI
    "MiniAIModel",  # Deprecated: use PrajapattAIModel
    "FlashAttention",
    "StandardAttention",
    "TokenEmbedding",
    "PositionalEmbedding",
]
