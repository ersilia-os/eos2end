"""
Transformer-based models for sequence regression.
"""

import torch
import torch.nn as nn


class TransformerRegressor(nn.Module):
    """
    Transformer encoder-based regressor for sequence-to-value prediction.

    Args:
        vocab_size: Vocabulary size for token embedding
        d_model: Model embedding dimension (default: 256)
        d_ff_ratio: Feed-forward dimension ratio (default: 4)
        num_heads: Number of attention heads (default: 2)
        num_layers: Number of transformer encoder layers (default: 2)
        max_seq_length: Maximum sequence length (default: 768)
        dropout: Dropout probability (default: 0.1)
        mlp_hidden: Hidden dimension for regression head (default: 128)
    """

    def __init__(self, vocab_size, d_model=256, d_ff_ratio=4, num_heads=2, num_layers=2,
                 max_seq_length=768, dropout=0.1, mlp_hidden=128):
        super(TransformerRegressor, self).__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_length, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model*d_ff_ratio,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.regressor = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1)
        )

    def forward(self, x):
        """
        x: Tensor of shape [batch_size, seq_len]
        Returns: Tensor of shape [batch_size, 1]
        """
        B, L = x.shape
        x = self.embedding(x)                            # [B, L, D]
        x = x + self.pos_embedding[:, :L, :]             # [B, L, D]
        x = self.transformer_encoder(x)                  # [B, L, D]
        x = x.mean(dim=1)                                # Mean pooling → [B, D]
        out = self.regressor(x)                          # → [B, 1]
        return out
