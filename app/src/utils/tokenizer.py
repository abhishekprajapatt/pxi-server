"""Simple tokenizer for text processing"""

import re
from typing import List, Dict, Optional
from collections import defaultdict
from config import CONFIG


class SimpleTokenizer:
    """Basic byte-pair encoding tokenizer"""
    
    def __init__(self, vocab_size: int = None):
        self.vocab_size = vocab_size or CONFIG['vocab_size']
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab = {}
        self._build_vocab()
    
    def _build_vocab(self):
        """Build basic vocabulary"""
        # Special tokens
        special_tokens = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "<unk>": 3,
        }
        
        self.word_to_id = special_tokens.copy()
        self.id_to_word = {v: k for k, v in special_tokens.items()}
        
        # Common words and characters
        next_id = len(special_tokens)
        
        # Add common English words
        common_words = [
            "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
            "it", "for", "not", "on", "with", "he", "as", "you", "do", "at"
        ]
        
        for word in common_words:
            if next_id < self.vocab_size:
                self.word_to_id[word] = next_id
                self.id_to_word[next_id] = word
                next_id += 1
        
        # Add characters
        for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
            if next_id < self.vocab_size:
                self.word_to_id[c] = next_id
                self.id_to_word[next_id] = c
                next_id += 1
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs
        
        Args:
            text: input text
        Returns:
            token_ids: list of token IDs
        """
        # Add BOS token
        tokens = [self.word_to_id["<bos>"]]
        
        # Split into words
        words = text.lower().split()
        
        for word in words:
            if word in self.word_to_id:
                tokens.append(self.word_to_id[word])
            else:
                # Split into characters if word not in vocab
                for char in word:
                    if char in self.word_to_id:
                        tokens.append(self.word_to_id[char])
                    else:
                        tokens.append(self.word_to_id["<unk>"])
        
        # Add EOS token
        tokens.append(self.word_to_id["<eos>"])
        
        return tokens
    
    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs to text
        
        Args:
            token_ids: list of token IDs
        Returns:
            text: decoded text
        """
        words = []
        
        for token_id in token_ids:
            if token_id in self.id_to_word:
                word = self.id_to_word[token_id]
                
                # Skip special tokens
                if word.startswith("<") and word.endswith(">"):
                    continue
                
                words.append(word)
        
        return " ".join(words)
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size"""
        return len(self.word_to_id)
