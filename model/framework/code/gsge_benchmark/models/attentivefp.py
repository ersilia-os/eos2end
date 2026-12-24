"""
AttentiveFP-based models for graph-level regression.
"""

import torch
import torch.nn as nn
from torch_geometric.nn.models.attentive_fp import AttentiveFP


class AttentiveFP_(nn.Module):
    """
    Wrapper around PyTorch Geometric's AttentiveFP model.

    Args:
        in_channels: Number of input node features (default: 9)
        hidden_channels: Hidden layer dimension (default: 128)
        out_channels: Output embedding dimension (default: 128)
        edge_dim: Edge feature dimension (default: 3)
        num_layers: Number of message passing layers (default: 2)
        num_timesteps: Number of GRU timesteps (default: 2)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        in_channels=9,
        hidden_channels=128,
        out_channels=128,
        edge_dim=3,
        num_layers=2,
        num_timesteps=2,
        dropout=0.1
    ):
        super().__init__()

        self.output_dim = out_channels

        self.encoder = AttentiveFP(
            in_channels,
            hidden_channels,
            out_channels,
            edge_dim,
            num_layers,
            num_timesteps,
            dropout
        )

    def forward(self, batch):
        return self.encoder(batch.x.float(), batch.edge_index, batch.edge_attr.float(), batch.batch)
