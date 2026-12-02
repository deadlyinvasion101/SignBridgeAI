"""SignBridge AI — SignCLIP Configuration.

Configuration parameters for Contrastive Visual-Text Pretraining of Continuous ISL
against frozen sentence-transformers/all-MiniLM-L6-v2 embeddings.
"""

from dataclasses import dataclass
from pathlib import Path
import torch


@dataclass
class SignCLIPConfig:
    """Configuration for SignCLIP visual-text contrastive pretraining."""

    project_root: Path = Path(__file__).resolve().parent.parent.parent
    checkpoint_dir: Path = project_root / "checkpoints" / "sign_clip"
    dataset_dir: Path = project_root / "datasets" / "continuous_isl"
    poses_dir: Path = dataset_dir / "poses"
    processed_dir: Path = dataset_dir / "processed"
    embeddings_dir: Path = dataset_dir / "text_embeddings"
    manifest_path: Path = dataset_dir / "manifest_5k.csv"

    # Tracking & Landmark Scope: Hands + Upper-body only (Zero face, zero nose)
    num_pose_landmarks: int = 8
    num_left_hand_landmarks: int = 21
    num_right_hand_landmarks: int = 21
    input_feature_dim: int = 300  # 150 spatial + 150 velocity
    max_frames: int = 150

    # Visual Transformer Architecture (Lightweight, fits comfortably on RTX 4050 6GB)
    d_model: int = 256
    n_heads: int = 4
    num_encoder_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.15
    projection_dim: int = 384  # Maps to MiniLM-L6-v2 384-D text space

    # Temporal Pooling Options: "mean" or "temporal_attention"
    pooling_type: str = "temporal_attention"
    num_temporal_queries: int = 4

    # Contrastive Loss Options: "hard_infonce" or "group_aware"
    loss_type: str = "group_aware"
    intra_broadcast_weight: float = 0.50
    semantic_similarity_threshold: float = 0.30
    near_duplicate_threshold: float = 0.85
    clips_per_video: int = 2

    # Text Encoder Specification
    text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    text_embedding_dim: int = 384

    # Contrastive Learning Hyperparameters
    init_temperature: float = 0.07  # Standard InfoNCE temperature
    max_temperature: float = 100.0  # Logit scale ceiling (exp(logit_scale) <= 100)
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    num_epochs: int = 25
    warmup_epochs: int = 2
    use_amp: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
