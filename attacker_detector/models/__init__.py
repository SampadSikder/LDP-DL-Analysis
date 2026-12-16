"""Models module - Neural network architectures for attacker detection."""

from .mlp import RobustAttackerDetector
from .attention import AttentionAttackerDetector, MultiHeadAttention
from .ft_transformer import FTTransformer, FT_TRANSFORMER_HP_KEYS


def get_model(model_type: str, input_dim: int, **kwargs):
    """
    Factory function to create models by type.

    Args:
        model_type: Type of model ('mlp', 'attention', 'ft_transformer')
        input_dim: Number of input features
        **kwargs: Additional model-specific arguments (e.g., dropout_rate, hidden_dim, num_heads)

    Returns:
        Instantiated PyTorch model

    Raises:
        ValueError: If model_type is not supported
    """
    models = {
        'mlp': RobustAttackerDetector,
        'attention': AttentionAttackerDetector,
        'ft_transformer': FTTransformer,
    }

    if model_type not in models:
        raise ValueError(
            f"Unknown model type: '{model_type}'. "
            f"Available models: {list(models.keys())}"
        )

    return models[model_type](input_dim, **kwargs)


__all__ = [
    'RobustAttackerDetector',
    'AttentionAttackerDetector', 'MultiHeadAttention',
    'FTTransformer', 'FT_TRANSFORMER_HP_KEYS',
    'get_model',
]
