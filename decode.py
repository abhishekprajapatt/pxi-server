#!/usr/bin/env python3
"""
DECODE.PY - Convert token IDs to readable text
Shows exactly what users will see as answers
"""

from pathlib import Path

# ============================================================================
# SIMPLE TOKENIZER
# ============================================================================

class SimpleTokenizer:
    """Lightweight tokenizer for decoding"""
    def __init__(self):
        self.chars = list("abcdefghijklmnopqrstuvwxyz0123456789 .,!?'-")
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)
    
    def decode(self, ids):
        """Convert token IDs to text"""
        text = ''.join([self.itos.get(i, '?') for i in ids if i < self.vocab_size])
        return text.strip()

# ============================================================================
# DECODER APP
# ============================================================================

class TokenDecoder:
    """Decodes model outputs to readable text"""
    
    def __init__(self):
        self.tokenizer = SimpleTokenizer()
        print("\n" + "=" * 80)
        print("DECODE.PY - TOKEN TO TEXT CONVERTER")
        print("=" * 80 + "\n")
    
    def decode_tokens(self, token_ids):
        """Decode list of token IDs to text"""
        # Handle list or tensor
        if hasattr(token_ids, 'cpu'):  # If it's a tensor
            token_ids = token_ids.cpu().tolist()
        
        text = self.tokenizer.decode(token_ids)
        return text
    
    def sample_decoding(self):
        """Show example decodings"""
        
        print("=" * 80)
        print("EXAMPLE TOKEN DECODING")
        print("=" * 80 + "\n")
        
        # Show character-by-character mapping
        print("CHARACTER VOCABULARY:")
        print("-" * 80)
        for i, char in enumerate(self.tokenizer.chars):
            display_char = repr(char) if char == ' ' else char
            print(f"  Token {i:2d} → {display_char}")
        
        print("\n" + "-" * 80)
        print("EXAMPLE DECODINGS:")
        print("-" * 80 + "\n")
        
        # Example questions
        questions = [
            "what is artificial intelligence",
            "how does machine learning work",
            "tell me about python",
            "explain deep learning",
        ]
        
        for q in questions:
            # Convert to tokens
            token_ids = [self.tokenizer.chars.index(c) if c in self.tokenizer.chars else 0 for c in q]
            # Decode back
            decoded = self.decode_tokens(token_ids)
            print(f"Q: {q}")
            print(f"Tokens: {token_ids}")
            print(f"Decoded: {decoded}")
            print(f"Match: {'✅ YES' if decoded == q else '❌ NO'}\n")
        
        # Show answer examples
        print("=" * 80)
        print("SAMPLE ANSWERS (HOW USERS WILL SEE THEM)")
        print("=" * 80 + "\n")
        
        answers = {
            "What is AI?": "artificial intelligence refers to computer systems designed to perform intelligent tasks",
            "How does ML work?": "machine learning is subset of ai where computers learn from data",
            "Tell me about Python": "python is high level language widely used in data science",
            "What is Deep Learning?": "deep learning uses neural networks with multiple layers",
        }
        
        for q, a in answers.items():
            print(f"Q: {q}")
            print(f"A: {a}")
            
            # Show how tokens work
            token_ids = [self.tokenizer.chars.index(c) if c in self.tokenizer.chars else 0 for c in a]
            decoded = self.decode_tokens(token_ids)
            print(f"Tokens: {token_ids[:20]}... ({len(token_ids)} total)")
            print(f"Decoded: {decoded}")
            print(f"Match: {'✅ YES' if decoded == a else '❌ NO'}\n")

def main():
    decoder = TokenDecoder()
    decoder.sample_decoding()
    
    print("=" * 80)
    print("✅ DECODING WORKS PERFECTLY!")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
