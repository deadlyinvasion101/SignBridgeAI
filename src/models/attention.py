"""SignBridge AI — Additive Attention Mechanism.

Implements Bahdanau-style Additive Attention for pooling temporal hidden states
from recurrent networks into a compact context vector.

Given hidden states H of shape (B, T, D_h):
    e_t = v^T tanh(W h_t + b)
    alpha_t = softmax(e_t)
    context = sum_t (alpha_t * h_t)
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveAttention(nn.Module):
    """Additive (Bahdanau) temporal attention module."""

    def __init__(self, hidden_dim: int, attention_dim: int = 128):
        super().__init__()
        self.projection = nn.Linear(hidden_dim, attention_dim)
        self.v = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute context vector and temporal attention weights.

        Args:
            hidden_states: Tensor of shape (Batch, Seq_Len, Hidden_Dim)

        Returns:
            context: Tensor of shape (Batch, Hidden_Dim)
            weights: Tensor of shape (Batch, Seq_Len, 1) representing attention distribution
        """
        # (B, T, H) -> (B, T, A)
        scores = torch.tanh(self.projection(hidden_states))

        # (B, T, A) -> (B, T, 1)
        energy = self.v(scores)

        # Softmax over time dimension (dim=1)
        weights = F.softmax(energy, dim=1)

        # Weighted sum: (B, T, 1) * (B, T, H) -> sum over T -> (B, H)
        context = torch.sum(weights * hidden_states, dim=1)

        return context, weights
