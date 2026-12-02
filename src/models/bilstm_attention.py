"""SignBridge AI — Bidirectional LSTM with Additive Attention Network.

Architecture:
    Input: (Batch, Seq_Len=64, Feature_Dim=108)
      │
      ▼
    LayerNorm(108)  [Stabilizes landmark magnitude variations]
      │
      ▼
    Bidirectional LSTM (2 layers, hidden=256, dropout=0.3)
      │ Output: (Batch, 64, 512)
      ▼
    Additive Temporal Attention Pooling
      │ Context: (Batch, 512)  [+ Attention weights for explainability]
      ▼
    Classification Head:
      Linear(512, 256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.5)
      Linear(256, num_classes=25)
      │ Output Logits: (Batch, 25)
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn

from .attention import AdditiveAttention


class BiLSTMAttention(nn.Module):
    """Bidirectional LSTM with Additive Attention for Isolated Sign Language Recognition."""

    def __init__(
        self,
        input_size: int = 108,
        hidden_size: int = 256,
        num_layers: int = 2,
        num_classes: int = 25,
        dropout: float = 0.5,
        lstm_dropout: float = 0.3,
        attention_dim: int = 128,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        # Input normalization per timestep
        self.input_norm = nn.LayerNorm(input_size)

        # Bidirectional LSTM backbone
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if num_layers > 1 else 0.0,
        )

        # BiLSTM produces 2 * hidden_size output features
        lstm_out_dim = hidden_size * 2

        # Temporal attention pooling
        self.attention = AdditiveAttention(
            hidden_dim=lstm_out_dim, attention_dim=attention_dim
        )

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass.

        Args:
            x: Input tensor of shape (Batch, Seq_Len, Input_Size)
            return_attention: If True, returns attention weights along with logits

        Returns:
            logits: (Batch, num_classes)
            attention_weights: (Batch, Seq_Len, 1) if return_attention=True, else None
        """
        # (B, T, D)
        normed = self.input_norm(x)

        # (B, T, 2 * H)
        lstm_out, _ = self.lstm(normed)

        # (B, 2 * H), (B, T, 1)
        context, attn_weights = self.attention(lstm_out)

        # (B, num_classes)
        logits = self.classifier(context)

        if return_attention:
            return logits, attn_weights
        return logits, None
