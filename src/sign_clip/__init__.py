"""SignBridge AI — SignCLIP Module.

Contrastive Visual-Text Pretraining for Continuous Indian Sign Language (ISL).
"""

from SignBridgeAI.src.sign_clip.config import SignCLIPConfig
from SignBridgeAI.src.sign_clip.dataset import (
    GroupAwareBatchSampler,
    SignCLIPDataset,
    SourceVideoAwareBatchSampler,
    collate_sign_clip,
)
from SignBridgeAI.src.sign_clip.model import (
    PositionalEncoding,
    SignCLIPModel,
    SpatialTemporalSignTransformerEncoder,
    TemporalQueryAttentionPooling,
)

__all__ = [
    "SignCLIPConfig",
    "SignCLIPDataset",
    "SignCLIPModel",
    "SpatialTemporalSignTransformerEncoder",
    "TemporalQueryAttentionPooling",
    "PositionalEncoding",
    "SourceVideoAwareBatchSampler",
    "GroupAwareBatchSampler",
    "collate_sign_clip",
]
