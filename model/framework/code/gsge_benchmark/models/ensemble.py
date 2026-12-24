"""
Ensemble model wrapper for averaging predictions across multiple trained models.
"""

import copy
import torch
import torch.nn as nn


class EnsembleModel(nn.Module):
    """
    Ensemble wrapper that loads multiple model checkpoints and averages predictions.

    Args:
        base_model: Base model architecture (will be deep-copied for each checkpoint)
        weight_paths: List of paths to model checkpoint files
        return_std: If True, return both mean and std of predictions (default: False)
        device: Device for model inference (default: 'cpu')
    """

    def __init__(self, base_model, weight_paths, return_std=False, device='cpu'):
        super(EnsembleModel, self).__init__()
        self.models = nn.ModuleList()
        self.return_std = return_std
        self.device = device

        for path in weight_paths:
            model_copy = copy.deepcopy(base_model).to(self.device)
            state_dict = torch.load(path, map_location=self.device, weights_only=True)
            if 'state_dict' in state_dict:  # handle checkpoint dicts
                state_dict = state_dict['state_dict']
            model_copy.load_state_dict(state_dict)
            model_copy.eval()
            self.models.append(model_copy)

    def forward(self, x):
        outputs = []
        for model in self.models:
            with torch.no_grad():
                outputs.append(model(x).unsqueeze(0))  # (1, batch, out_dim)

        outputs = torch.cat(outputs, dim=0)  # (n_models, batch, out_dim)
        mean_output = outputs.mean(dim=0)

        if self.return_std:
            std_output = outputs.std(dim=0)
            return mean_output, std_output
        else:
            return mean_output
