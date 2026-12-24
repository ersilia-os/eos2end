"""
LSTM-based models for sequence regression.
"""

import torch
import torch.nn as nn


class LSTMRegressor(nn.Module):
    """
    Standard LSTM-based regressor for sequence-to-value prediction.

    Args:
        vocab_size: Vocabulary size for token embedding
        d_model: Hidden state dimension (default: 256)
        num_layers: Number of LSTM layers (default: 2)
        dropout: Dropout probability (default: 0.1)
        mlp_hidden: Hidden dimension for regression head (default: 128)
    """

    def __init__(self, vocab_size, d_model=256, num_layers=2, dropout=0.1, mlp_hidden=128):
        super(LSTMRegressor, self).__init__()

        # Embedding layer (since LSTM takes embeddings, not token indices)
        self.embedding = nn.Embedding(vocab_size, d_model)

        # Standard LSTM backbone
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Regression head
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
        x = self.embedding(x)       # [B, L, D]
        x, _ = self.lstm(x)         # [B, L, D]
        x = x.mean(dim=1)           # Mean pooling over sequence length → [B, D]
        out = self.regressor(x)     # Final output → [B, 1]
        return out
