"""SignBridge AI — Model Architectures and Factory."""

from typing import Any, Dict
import torch.nn as nn

from .attention import AdditiveAttention
from .bilstm_attention import BiLSTMAttention
from .gru import GRUBaseline


def build_model(config: Dict[str, Any]) -> nn.Module:
    """Factory function to instantiate models from configuration dict."""
    model_cfg = config.get("model", {})
    arch = model_cfg.get("architecture", "bilstm_attention").lower().strip()

    input_size = int(model_cfg.get("input_size", 108))
    hidden_size = int(model_cfg.get("hidden_size", 256))
    num_layers = int(model_cfg.get("num_layers", 2))
    num_classes = int(model_cfg.get("num_classes", 25))
    dropout = float(model_cfg.get("dropout", 0.5))

    if arch in ("bilstm_attention", "bilstm_attn", "bilstm"):
        return BiLSTMAttention(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
            dropout=dropout,
        )
    elif arch == "gru":
        return GRUBaseline(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown model architecture: '{arch}'")


__all__ = ["AdditiveAttention", "BiLSTMAttention", "GRUBaseline", "build_model"]
