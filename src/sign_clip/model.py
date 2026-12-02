"""SignBridge AI — SignCLIP Model Architecture.

Lightweight Spatial-Temporal Transformer visual encoder paired with frozen sentence-transformers
all-MiniLM-L6-v2 embeddings via a symmetric InfoNCE contrastive objective.
"""

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from SignBridgeAI.src.sign_clip.config import SignCLIPConfig


class PositionalEncoding(nn.Module):
    """Sinusoidal temporal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to x: [B, T, d_model]."""
        T = x.size(1)
        return x + self.pe[:, :T, :]


class TemporalQueryAttentionPooling(nn.Module):
    """Learned Temporal Query-Attention Pooling.

    Attends over variable-length encoded sign frames using K learned temporal queries,
    allowing distinct queries to specialize in different temporal phases (e.g. sign initiation,
    peak stroke, resolution) while strictly obeying key padding masks.
    """

    def __init__(self, d_model: int, num_queries: int = 4, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_queries

        # Learned temporal query embeddings [num_queries, d_model]
        self.queries = nn.Parameter(torch.randn(num_queries, d_model) * (1.0 / math.sqrt(d_model)))

        # Multihead cross-attention: Queries attend to frame keys/values
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Attend over encoded frames and return flattened multi-query representation [B, num_queries * d_model]."""
        B = h.size(0)
        q = self.queries.unsqueeze(0).expand(B, -1, -1)  # [B, num_queries, d_model]

        key_padding_mask = ~mask if mask is not None else None
        attn_out, _ = self.cross_attn(
            query=q,
            key=h,
            value=h,
            key_padding_mask=key_padding_mask,
        )
        attn_out = self.norm(q + attn_out)  # [B, num_queries, d_model]
        pooled = attn_out.reshape(B, self.num_queries * self.d_model)
        return pooled


class SpatialTemporalSignTransformerEncoder(nn.Module):
    """Lightweight 4-layer Spatial-Temporal Transformer Encoder for continuous ISL pose sequences."""

    def __init__(self, config: SignCLIPConfig):
        super().__init__()
        self.config = config

        # 1. Spatial-temporal feature projection
        self.input_proj = nn.Sequential(
            nn.Linear(config.input_feature_dim, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )

        # 2. Sinusoidal temporal positional encoding
        self.pos_encoder = PositionalEncoding(config.d_model, max_len=config.max_frames + 50)

        # 3. Transformer Encoder (4 layers, 4 heads, norm_first)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_encoder_layers,
            norm=nn.LayerNorm(config.d_model),
        )

        # 4. Temporal Pooling Layer
        if config.pooling_type == "temporal_attention":
            self.temporal_pool = TemporalQueryAttentionPooling(
                d_model=config.d_model,
                num_queries=config.num_temporal_queries,
                n_heads=config.n_heads,
                dropout=config.dropout,
            )
            pooled_dim = config.num_temporal_queries * config.d_model
        else:
            self.temporal_pool = None
            pooled_dim = config.d_model

        # 5. Trainable Projection Head to 384 dimensions
        self.projection_head = nn.Sequential(
            nn.Linear(pooled_dim, config.projection_dim),
            nn.GELU(),
            nn.LayerNorm(config.projection_dim),
            nn.Dropout(0.10),
            nn.Linear(config.projection_dim, config.projection_dim),
        )

    def forward(
        self,
        x: torch.Tensor,                    # [B, T, 300]
        mask: Optional[torch.Tensor] = None # [B, T] (True for valid frames)
    ) -> torch.Tensor:
        """Encode sign sequence and project to normalized 384-D semantic embedding."""
        B, T, _ = x.shape

        if mask is None:
            mask = torch.ones((B, T), dtype=torch.bool, device=x.device)

        # Project features
        h = self.input_proj(x)              # [B, T, d_model]
        h = h.masked_fill(~mask.unsqueeze(-1), 0.0)

        # Add temporal position encoding
        h = self.pos_encoder(h)
        h = h.masked_fill(~mask.unsqueeze(-1), 0.0)

        # Transformer encoder self-attention
        src_key_padding_mask = ~mask
        h_enc = self.transformer_encoder(h, src_key_padding_mask=src_key_padding_mask)
        h_enc = h_enc.masked_fill(~mask.unsqueeze(-1), 0.0)

        # Temporal Pooling
        if self.temporal_pool is not None:
            pooled = self.temporal_pool(h_enc, mask=mask)
        else:
            # Masked Mean Pooling fallback
            lengths = mask.sum(dim=-1, keepdim=True).clamp(min=1)  # [B, 1]
            pooled = h_enc.sum(dim=1) / lengths                    # [B, d_model]

        # Project to 384-D semantic text space
        v_proj = self.projection_head(pooled)                  # [B, 384]

        # L2 normalize embedding
        v_norm = F.normalize(v_proj, p=2, dim=-1)
        return v_norm
        v_norm = F.normalize(v_proj, p=2, dim=-1)
        return v_norm


class SignCLIPModel(nn.Module):
    """Symmetric InfoNCE Contrastive Sign-Language-Image-Pretraining (SignCLIP)."""

    def __init__(self, config: Optional[SignCLIPConfig] = None):
        super().__init__()
        self.config = config or SignCLIPConfig()

        self.visual_encoder = SpatialTemporalSignTransformerEncoder(self.config)

        # Learnable logit scale (temperature parameter)
        init_scale = float(np.log(1.0 / self.config.init_temperature))
        self.logit_scale = nn.Parameter(torch.ones([]) * init_scale)

    def encode_video(
        self,
        features: torch.Tensor,             # [B, T, 300]
        mask: Optional[torch.Tensor] = None # [B, T]
    ) -> torch.Tensor:
        """Return normalized 384-D visual embedding."""
        return self.visual_encoder(features, mask=mask)

    def compute_similarity(
        self,
        v_embeddings: torch.Tensor,         # [B, 384]
        t_embeddings: torch.Tensor,         # [M, 384]
    ) -> torch.Tensor:
        """Compute temperature-scaled cosine similarity matrix [B, M]."""
        scale = self.logit_scale.exp().clamp(max=self.config.max_temperature)
        return scale * torch.mm(v_embeddings, t_embeddings.t())

    def forward(
        self,
        features: torch.Tensor,             # [B, T, 300]
        text_embeddings: torch.Tensor,      # [B, 384] (Pre-normalized)
        mask: Optional[torch.Tensor] = None, # [B, T]
        texts: Optional[List[str]] = None,
        video_refs: Optional[List[str]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Forward pass computing symmetric contrastive loss (hard InfoNCE or Group-Aware / Multi-Positive)."""
        v_embeddings = self.visual_encoder(features, mask=mask)  # [B, 384]
        t_embeddings = F.normalize(text_embeddings, p=2, dim=-1) # [B, 384]

        B = v_embeddings.size(0)

        # Scaled cosine similarity matrix [B, B]
        scale = self.logit_scale.exp().clamp(max=self.config.max_temperature)
        logits_v2t = scale * torch.mm(v_embeddings, t_embeddings.t())
        logits_t2v = logits_v2t.t()

        # Build ground-truth target distribution
        with torch.no_grad():
            text_sim = torch.mm(t_embeddings, t_embeddings.t())  # [B, B]
            targets = torch.eye(B, device=features.device, dtype=torch.float32)
            soft_pos_count = 0

            loss_type = getattr(self.config, "loss_type", "group_aware")
            if loss_type == "group_aware":
                intra_w = getattr(self.config, "intra_broadcast_weight", 0.50)
                sem_thresh = getattr(self.config, "semantic_similarity_threshold", 0.30)
                dup_thresh = getattr(self.config, "near_duplicate_threshold", 0.85)

                for i in range(B):
                    for j in range(B):
                        if i == j:
                            continue

                        s_ij = float(text_sim[i, j].item())
                        is_same_broadcast = (video_refs is not None and video_refs[i] == video_refs[j])
                        is_text_dup = (texts is not None and texts[i].strip().lower() == texts[j].strip().lower())

                        if is_same_broadcast:
                            # Intra-broadcast soft positive if semantically consistent
                            if s_ij >= sem_thresh:
                                targets[i, j] = intra_w * s_ij
                                soft_pos_count += 1
                        else:
                            # Inter-broadcast: soft positive only for near-duplicate captions
                            if is_text_dup or s_ij >= dup_thresh:
                                targets[i, j] = 0.80 * max(0.5, s_ij)
                                soft_pos_count += 1
            else:
                # Hard InfoNCE with exact duplicate handling
                if texts is not None:
                    for i in range(B):
                        for j in range(B):
                            if i != j and (texts[i].strip().lower() == texts[j].strip().lower() or text_sim[i, j] > 0.96):
                                targets[i, j] = 1.0
                                soft_pos_count += 1

            # Row/col normalize target distribution
            targets_v2t = targets / targets.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            targets_t2v = targets.t() / targets.t().sum(dim=-1, keepdim=True).clamp(min=1e-6)

        # Cross entropy with soft targets
        loss_v2t = -torch.sum(targets_v2t * F.log_softmax(logits_v2t, dim=-1), dim=-1).mean()
        loss_t2v = -torch.sum(targets_t2v * F.log_softmax(logits_t2v, dim=-1), dim=-1).mean()
        total_loss = 0.5 * (loss_v2t + loss_t2v)

        # Compute batch retrieval accuracy
        with torch.no_grad():
            v2t_top1 = (logits_v2t.argmax(dim=-1) == torch.arange(B, device=features.device)).float().mean().item()
            t2v_top1 = (logits_t2v.argmax(dim=-1) == torch.arange(B, device=features.device)).float().mean().item()
            pos_sim = torch.diagonal(torch.mm(v_embeddings, t_embeddings.t())).mean().item()

        metrics = {
            "loss": total_loss.item(),
            "loss_v2t": loss_v2t.item(),
            "loss_t2v": loss_t2v.item(),
            "v2t_top1": v2t_top1 * 100.0,
            "t2v_top1": t2v_top1 * 100.0,
            "pos_sim": pos_sim,
            "soft_pos_count": soft_pos_count,
            "temperature": float(1.0 / scale.item()),
        }

        return total_loss, metrics
