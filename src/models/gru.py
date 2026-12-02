"""SignBridge AI — GRU Baseline Network.

Provides a lightweight Gated Recurrent Unit baseline for isolated ISL classification.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn


class GRUBaseline(nn.Module):
    """Standard 2-layer GRU sequence classifier."""

    def __init__(
        self,
        input_size: int = 108,
        hidden_size: int = 256,
        num_layers: int = 2,
        num_classes: int = 25,
        dropout: float = 0.5,
        gru_dropout: float = 0.3,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        normed = self.input_norm(x)
        gru_out, h_n = self.gru(normed)
        # Last hidden state of top layer
        last_hidden = h_n[-1]
        logits = self.classifier(last_hidden)
        return logits, None
