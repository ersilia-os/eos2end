"""
Model architectures for cyclic peptide membrane permeability prediction.

Provides:
- GCN-based models (ConvGraphEncoder, GSGE_MM_model)
- MLP models
- Sequential models (Transformer, LSTM, xLSTM)
- AttentiveFP model
- Ensemble model wrapper
- Model factory function (init_model)
"""

from gsge_benchmark.models.gcn import ConvGraphEncoder, GSGE_MM_model
from gsge_benchmark.models.mlp import MLP
from gsge_benchmark.models.transformer import TransformerRegressor
from gsge_benchmark.models.lstm import LSTMRegressor
from gsge_benchmark.models.attentivefp import AttentiveFP_
from gsge_benchmark.models.ensemble import EnsembleModel

# Try to import xLSTM (optional dependency)
try:
    from gsge_benchmark.models.xlstm import xLSTMRegressor
    _HAS_XLSTM = True
except (ImportError, OSError):
    _HAS_XLSTM = False
    xLSTMRegressor = None


# Model registry mapping model name strings to classes
MODEL_REGISTRY = {
    'ConvGraphEncoder': ConvGraphEncoder,
    'ConvGraphEncoder_v2': ConvGraphEncoder,  # Alias for backward compatibility
    'MLP': MLP,
    'GSGE_MM_model': GSGE_MM_model,
    'AttentiveFP': AttentiveFP_,
    'EnsembleModel': EnsembleModel,
    'TransformerRegressor': TransformerRegressor,
    'LSTMRegressor': LSTMRegressor,
}

if _HAS_XLSTM:
    MODEL_REGISTRY['xLSTMRegressor'] = xLSTMRegressor


def init_model(model, model_args):
    """
    Model factory function for dynamic model initialization.

    Args:
        model: Model name string (key in MODEL_REGISTRY)
        model_args: Dict of model constructor arguments

    Returns:
        Initialized model instance

    Example:
        >>> model = init_model('MLP', {'input_dim': 128, 'hidden_dim': 64, 'output_dim': 1})
    """
    args = model_args

    if model in MODEL_REGISTRY:
        return MODEL_REGISTRY[model](**args)
    else:
        raise ValueError(
            f"Unknown model '{model}'. Available models: {list(MODEL_REGISTRY.keys())}"
        )


__all__ = [
    'ConvGraphEncoder',
    'GSGE_MM_model',
    'MLP',
    'TransformerRegressor',
    'LSTMRegressor',
    'xLSTMRegressor',
    'AttentiveFP_',
    'EnsembleModel',
    'MODEL_REGISTRY',
    'init_model',
]
