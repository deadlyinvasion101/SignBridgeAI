"""SignBridge AI — Continuous ISL-to-English Translation Configuration.

Configuration parameters for the continuous Indian Sign Language (iSign / ISLTranslate)
dataset downloader, feature preprocessor, sequence-to-sequence translation model,
and inference engine.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import torch


@dataclass
class ContinuousTranslationConfig:
    """Master configuration for Continuous ISL Translation."""

    # Project directories
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent.parent)
    annotations_csv: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent
        / "datasets"
        / "metadata"
        / "isltranslate_isign"
        / "annotations.csv"
    )
    dataset_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent
        / "datasets"
        / "continuous_isl"
    )
    poses_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent
        / "datasets"
        / "continuous_isl"
        / "poses"
    )
    processed_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent
        / "datasets"
        / "continuous_isl"
        / "processed"
    )
    checkpoint_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent / "checkpoints"
    )
    best_checkpoint_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent
        / "checkpoints"
        / "continuous_translation_best.pt"
    )
    best_5k_checkpoint_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent
        / "checkpoints"
        / "continuous_translation_best_5k.pt"
    )
    spm_model_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent.parent
        / "checkpoints"
        / "spm_bpe_5k.model"
    )

    # Remote source repository
    hf_dataset_repo: str = "pedroodb/glosl-isl"
    hf_base_resolve_url: str = "https://huggingface.co/datasets/pedroodb/glosl-isl/resolve/main/"

    # Controlled Storage Budget Constraints
    storage_budget_gb: float = 25.0             # Strict safety cap (max 50-100 GB)
    default_max_samples: int = 1200             # Initial high-utility training subset
    train_ratio: float = 0.80
    dev_ratio: float = 0.10
    test_ratio: float = 0.10

    # Landmark Tracking Scope (Hands + Upper Body Only; Zero Face, Zero Nose)
    # MediaPipe Pose landmarks strictly used:
    # 11: left shoulder, 12: right shoulder,
    # 13: left elbow, 14: right elbow,
    # 15: left wrist, 16: right wrist,
    # 23: left hip, 24: right hip
    # (Nose landmark 0 and all facial landmarks are strictly removed)
    upper_body_pose_indices: List[int] = field(
        default_factory=lambda: [11, 12, 13, 14, 15, 16, 23, 24]
    )
    num_pose_landmarks: int = 8                 # 8 upper-body points (no nose)
    num_left_hand_landmarks: int = 21           # 21 finger/palm points
    num_right_hand_landmarks: int = 21          # 21 finger/palm points
    coords_per_landmark: int = 3                # (x, y, z)
    include_motion_deltas: bool = True          # First-order temporal velocity [P(t) - P(t-1)]

    # Sequence lengths
    max_frames: int = 150                       # Max input temporal sequence length
    max_target_tokens: int = 32                 # Max English sentence length (words)

    # Architecture & Training Hyperparameters (Optimized for RTX 4050 6GB + 16GB RAM)
    d_model: int = 256
    encoder_hidden_dim: int = 256
    decoder_hidden_dim: int = 256
    n_encoder_layers: int = 2
    n_decoder_layers: int = 1
    dropout: float = 0.20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 16
    num_epochs: int = 25
    use_amp: bool = True                        # Mixed precision for RTX 4050

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def raw_spatial_feature_dim(self) -> int:
        """Total spatial coordinates: (8 pose + 21 left + 21 right) * 3 = 150."""
        num_points = self.num_pose_landmarks + self.num_left_hand_landmarks + self.num_right_hand_landmarks
        return num_points * self.coords_per_landmark

    @property
    def input_feature_dim(self) -> int:
        """Spatial features + temporal motion deltas: 150 * 2 = 300."""
        base = self.raw_spatial_feature_dim
        return base * 2 if self.include_motion_deltas else base
