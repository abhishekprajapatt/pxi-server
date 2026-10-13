#!/usr/bin/env python3
"""
Prajapatt AI Configuration File
Configuration for the JAX/Flax from-scratch model and its hosted trainer.
"""

# ============================================================================
# PXI 800M architecture target for hosted training.
# ============================================================================
CONFIG = {
    'brand_name': 'PXI',
    'brand_full_name': 'Prajapatt eXtreme Intelligence',
    'model_name': 'PXI-800M',
    'hidden_dim': 1280,
    'num_layers': 40,
    'num_heads': 20,            # 1280 / 20 = 64 dimensions per head
    'vocab_size': 4096,
    'seq_len': 2048,
    'ff_dim': 5120,             # 4x hidden_dim
    'dropout': 0.1,

    # These are starter values, not a recipe for frontier-level quality.
    'batch_size': 1,
    'learning_rate': 2e-4,
    'epochs': 3,
    'auto_train_epochs': 1,
    'weight_decay': 0.01,

    'verbose': False,
}


def calc_total_params():
    """Count parameters in the current untied-embedding Flax transformer."""
    hidden = CONFIG['hidden_dim']
    layers = CONFIG['num_layers']
    vocab = CONFIG['vocab_size']
    seq_len = CONFIG['seq_len']
    ff_dim = CONFIG['ff_dim']

    token_embed = vocab * hidden
    pos_embed = seq_len * hidden

    # Four biased attention projections, two biased MLP projections,
    # and two LayerNorms per transformer block.
    attn = 4 * (hidden * hidden + hidden)
    mlp = (hidden * ff_dim + ff_dim) + (ff_dim * hidden + hidden)
    layer_norms = 4 * hidden
    per_layer = layer_norms + attn + mlp
    transformer_params = layers * per_layer
    final_ln = hidden + hidden
    lm_head = vocab * hidden
    total = token_embed + pos_embed + transformer_params + final_ln + lm_head

    if CONFIG.get('verbose', False):
        print(f"PXI architecture target: {total:,} parameters")
        print(f"  Token embeddings:       {token_embed:,}")
        print(f"  Positional embeddings:  {pos_embed:,}")
        print(f"  Transformer blocks:     {transformer_params:,}")
        print(f"  Final layer norm:       {final_ln:,}")
        print(f"  Language-model head:    {lm_head:,}")

    return total


def print_config():
    if CONFIG.get('verbose', False):
        print(
            f"\n=== {CONFIG['model_name']} CONFIG ===\n"
            f"hidden_dim = {CONFIG['hidden_dim']}\n"
            f"num_layers = {CONFIG['num_layers']}\n"
            f"num_heads = {CONFIG['num_heads']}\n"
            f"vocab_size = {CONFIG['vocab_size']}\n"
            f"total_params = {CONFIG['total_params']:,}\n"
            f"batch_size = {CONFIG['batch_size']}\n"
            f"learning_rate = {CONFIG['learning_rate']}\n"
            f"epochs = {CONFIG['epochs']}\n"
        )

CONFIG['total_params'] = calc_total_params()
if CONFIG.get('verbose', False):
    print_config()
