"""
Multi-layer Perceptron models.
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    A configurable MLP with multiple hidden layers (same size) and flexible activation function.

    Args:
        input_dim (int): Size of input features.
        hidden_dim (int): Size of all hidden layers.
        output_dim (int): Size of output layer.
        num_layers (int): Number of hidden layers.
        dropout (float): Dropout rate (default 0.0).
        activation_name (str): Activation function ('ReLU', 'GELU', 'LeakyReLU', 'SiLU').
        batch_norm (bool): Enable batch normalization between hidden layers (default False).
    """

    def __init__(self, input_dim, hidden_dim=128, output_dim=1, num_layers=1, dropout=0.0, activation_name='ReLU', batch_norm=False):
        super().__init__()

        self.output_dim = output_dim

        activation_map = {
            'ReLU': nn.ReLU(),
            'GELU': nn.GELU(),
            'LeakyReLU': nn.LeakyReLU(),
            'SiLU': nn.SiLU(),
        }

        key = activation_name
        if key not in activation_map:
            raise ValueError(f"Unsupported activation '{activation_name}'. Choose from: {list(activation_map.keys())}")

        activation = activation_map[key]

        self.num_layers = num_layers
        if num_layers != 0:

            layers = []

            # First layer
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(activation)
            layers.append(nn.Dropout(dropout))

            # Hidden layers
            for _ in range(num_layers - 1):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if batch_norm is True:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(activation)
                layers.append(nn.Dropout(dropout))

            # Output layer
            layers.append(nn.Linear(hidden_dim, output_dim))

            self.mlp = nn.Sequential(*layers)
        else:
            self.output_dim = input_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_layers != 0:
            return self.mlp(x)
        else:
            return x
