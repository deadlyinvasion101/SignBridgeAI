"""SignBridge AI — Continuous Sequence-to-Sequence Translation Model.

Encoder-Decoder neural architecture with Bahdanau attention designed for continuous
Indian Sign Language (ISL) temporal landmark sequences to English sentence generation.
"""

import random
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig


class BahdanauAttention(nn.Module):
    """Additive Bahdanau Attention mechanism aligning sign frames with English words."""

    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int = 128, temperature: float = 1.0):
        super().__init__()
        self.w_enc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.w_dec = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)
        self.temperature = temperature
        self.attn_dropout = nn.Dropout(0.10)

    def forward(
        self,
        decoder_state: torch.Tensor,       # [B, dec_dim]
        encoder_outputs: torch.Tensor,     # [B, T, enc_dim]
        mask: Optional[torch.Tensor] = None # [B, T] (True for valid frames)
    ) -> torch.Tensor:
        # dec_proj: [B, 1, attn_dim]
        dec_proj = self.w_dec(decoder_state).unsqueeze(1)
        # enc_proj: [B, T, attn_dim]
        enc_proj = self.w_enc(encoder_outputs)
        # energy: [B, T, 1] -> [B, T]
        energy = self.v(torch.tanh(enc_proj + dec_proj)).squeeze(-1)

        # Temperature scaling prevents sharp attention saturation at single frames
        if self.temperature != 1.0:
            energy = energy / self.temperature

        if mask is not None:
            fill_val = -1e4 if energy.dtype == torch.float16 else -1e9
            energy = energy.masked_fill(~mask, fill_val)

        attention_weights = F.softmax(energy, dim=-1)  # [B, T]
        if self.training:
            attention_weights = self.attn_dropout(attention_weights)
            attention_weights = attention_weights / (attention_weights.sum(dim=-1, keepdim=True) + 1e-8)
        return attention_weights


class ContinuousSignEncoder(nn.Module):
    """Temporal landmark sequence encoder."""

    def __init__(
        self,
        input_dim: int = 306,
        d_model: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        # Temporal convolution to capture short-range coarticulation
        self.temporal_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
        )
        self.conv_norm = nn.LayerNorm(d_model)

        # Bidirectional GRU
        self.rnn = nn.GRU(
            input_size=d_model,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.enc_out_dim = hidden_dim * 2  # Bidirectional
        self.fc_hidden = nn.Linear(self.enc_out_dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,                   # [B, T, input_dim]
        mask: Optional[torch.Tensor] = None # [B, T]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Project spatial-temporal features
        h = self.input_proj(x)              # [B, T, d_model]
        if mask is not None:
            h = h.masked_fill(~mask.unsqueeze(-1), 0.0)

        # 1D conv over temporal dimension
        conv_in = h.transpose(1, 2)         # [B, d_model, T]
        conv_out = F.relu(self.temporal_conv(conv_in)).transpose(1, 2)
        if mask is not None:
            conv_out = conv_out.masked_fill(~mask.unsqueeze(-1), 0.0)
        h = self.conv_norm(h + conv_out)
        if mask is not None:
            h = h.masked_fill(~mask.unsqueeze(-1), 0.0)

        # RNN encoding with sequence packing if mask is provided
        if mask is not None:
            lengths = mask.sum(dim=-1).cpu().clamp(min=1)
            packed_in = torch.nn.utils.rnn.pack_padded_sequence(
                h, lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, hidden = self.rnn(packed_in)
            outputs, _ = torch.nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=x.size(1)
            )
            outputs = outputs.masked_fill(~mask.unsqueeze(-1), 0.0)

            # Extract forward state at true sequence end (avoiding padding zeros)
            batch_size = x.size(0)
            final_forward_list = []
            for b in range(batch_size):
                v_len = int(lengths[b].item())
                final_forward_list.append(outputs[b, v_len - 1, :self.rnn.hidden_size])
            final_forward = torch.stack(final_forward_list, dim=0)
            final_backward = outputs[:, 0, self.rnn.hidden_size:]
            combined = torch.cat([final_forward, final_backward], dim=-1)
        else:
            outputs, hidden = self.rnn(h)
            final_forward = hidden[-2, :, :]
            final_backward = hidden[-1, :, :]
            combined = torch.cat([final_forward, final_backward], dim=-1)

        dec_init_hidden = torch.tanh(self.fc_hidden(combined))        # [B, hidden_dim]

        return outputs, dec_init_hidden


class ContinuousSignDecoder(nn.Module):
    """Autoregressive English translation decoder with attention."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        enc_dim: int = 512,
        dec_dim: int = 256,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attention = BahdanauAttention(enc_dim, dec_dim)
        self.rnn = nn.GRUCell(embed_dim + enc_dim, dec_dim)
        self.fc_out = nn.Sequential(
            nn.Linear(dec_dim + enc_dim + embed_dim, dec_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(dec_dim, vocab_size),
        )

    def forward(
        self,
        token: torch.Tensor,               # [B] current token ID
        hidden: torch.Tensor,              # [B, dec_dim]
        enc_outputs: torch.Tensor,         # [B, T, enc_dim]
        mask: Optional[torch.Tensor] = None # [B, T]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Embed token
        embedded = self.embedding(token)   # [B, embed_dim]

        # Calculate attention over encoder outputs
        attn_weights = self.attention(hidden, enc_outputs, mask=mask)  # [B, T]
        # Context vector: [B, enc_dim]
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)

        # Update decoder state with concatenated [embed, context]
        rnn_input = torch.cat([embedded, context], dim=-1)
        new_hidden = self.rnn(rnn_input, hidden)

        # Output projection over vocabulary
        out_input = torch.cat([new_hidden, context, embedded], dim=-1)
        logits = self.fc_out(out_input)    # [B, vocab_size]

        return logits, new_hidden, attn_weights


class ContinuousSignToEnglishModel(nn.Module):
    """Unified Sequence-to-Sequence Continuous ISL Translation Model."""

    def __init__(
        self,
        vocab_size: int,
        config: Optional[ContinuousTranslationConfig] = None,
    ):
        super().__init__()
        self.config = config or ContinuousTranslationConfig()
        self.vocab_size = vocab_size

        self.encoder = ContinuousSignEncoder(
            input_dim=self.config.input_feature_dim,
            d_model=self.config.d_model,
            hidden_dim=self.config.encoder_hidden_dim,
            num_layers=self.config.n_encoder_layers,
            dropout=self.config.dropout,
        )

        self.decoder = ContinuousSignDecoder(
            vocab_size=vocab_size,
            embed_dim=self.config.d_model // 2,
            enc_dim=self.encoder.enc_out_dim,
            dec_dim=self.config.decoder_hidden_dim,
            dropout=self.config.dropout,
        )

    def forward(
        self,
        features: torch.Tensor,            # [B, T, D]
        targets: torch.Tensor,             # [B, L]
        feature_mask: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        """Forward training pass returning logits [B, L, vocab_size]."""
        batch_size = features.shape[0]
        max_len = targets.shape[1]

        enc_outputs, hidden = self.encoder(features, mask=feature_mask)
        outputs = torch.zeros((batch_size, max_len, self.vocab_size), device=features.device)

        # First input token is always <sos> (assumed column 0 of targets)
        token = targets[:, 0]

        for t in range(1, max_len):
            logits, hidden, _ = self.decoder(token, hidden, enc_outputs, mask=feature_mask)
            outputs[:, t, :] = logits

            # Teacher forcing
            is_teacher_force = random.random() < teacher_forcing_ratio
            top1 = logits.argmax(dim=-1)
            token = targets[:, t] if is_teacher_force else top1

        return outputs

    def translate(
        self,
        features: torch.Tensor,            # [1, T, D] or [B, T, D]
        max_length: int = 30,
        sos_id: int = 1,
        eos_id: int = 2,
        repetition_penalty: float = 1.6,
        block_consecutive_repeats: bool = True,
        feature_mask: Optional[torch.Tensor] = None,
    ) -> List[int]:
        """Autoregressive inference generating English token sequence with repetition suppression."""
        self.eval()
        with torch.no_grad():
            if features.ndim == 2:
                features = features.unsqueeze(0)

            if feature_mask is None:
                feature_mask = torch.ones((features.size(0), features.size(1)), dtype=torch.bool, device=features.device)
            elif feature_mask.ndim == 1:
                feature_mask = feature_mask.unsqueeze(0)

            enc_outputs, hidden = self.encoder(features, mask=feature_mask)
            token = torch.tensor([sos_id], device=features.device, dtype=torch.long)
            generated_ids: List[int] = []

            for _ in range(max_length):
                logits, hidden, _ = self.decoder(token, hidden, enc_outputs, mask=feature_mask)

                # Apply repetition penalty to already generated tokens
                if repetition_penalty != 1.0 and len(generated_ids) > 0:
                    for prev_id in set(generated_ids):
                        if logits[0, prev_id] > 0:
                            logits[0, prev_id] /= repetition_penalty
                        else:
                            logits[0, prev_id] *= repetition_penalty

                # Block immediately repeating the previous token
                if block_consecutive_repeats and len(generated_ids) > 0:
                    logits[0, generated_ids[-1]] = -1e4

                pred_id = logits.argmax(dim=-1).item()

                if pred_id == eos_id:
                    break
                generated_ids.append(pred_id)
                token = torch.tensor([pred_id], device=features.device, dtype=torch.long)

        return generated_ids
