"""Configuration dataclasses for Phase 2 ISL Alphanumeric Recognition."""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "datasets" / "metadata" / "manifest_alphabet_features.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed" / "phase2_alphabet"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "phase2_alphabet"

# Checkpoint paths for baseline and canonical candidate models
BASELINE_CHECKPOINT_PATH = DEFAULT_CHECKPOINT_DIR / "best_alphabet_mlp.pt"
CANONICAL_CHECKPOINT_PATH = DEFAULT_CHECKPOINT_DIR / "canonical_v2" / "best_alphabet_mlp.pt"
CANONICAL_PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed" / "phase2_alphabet_canonical"
CANONICAL_MANIFEST_PATH = PROJECT_ROOT / "datasets" / "metadata" / "manifest_alphabet_canonical.csv"

# Runtime feature flag modes
ALPHABET_MODE_BASELINE = "baseline"
ALPHABET_MODE_CANONICAL = "canonical"
SUPPORTED_ALPHABET_MODES = (ALPHABET_MODE_BASELINE, ALPHABET_MODE_CANONICAL)
DEFAULT_ALPHABET_MODE = ALPHABET_MODE_BASELINE


def get_alphabet_runtime_mode() -> str:
    """Resolve active alphabet recognition runtime mode from environment or default."""
    import os
    env_mode = os.environ.get("SIGNBRIDGE_ALPHABET_MODE", "").strip().lower()
    if env_mode in SUPPORTED_ALPHABET_MODES:
        return env_mode
    return DEFAULT_ALPHABET_MODE


def resolve_alphabet_checkpoint(mode: Optional[str] = None) -> Path:
    """Resolve the checkpoint path corresponding to the requested or default runtime mode."""
    m = (mode or get_alphabet_runtime_mode()).strip().lower()
    if m == ALPHABET_MODE_CANONICAL:
        return CANONICAL_CHECKPOINT_PATH
    elif m == ALPHABET_MODE_BASELINE:
        return BASELINE_CHECKPOINT_PATH
    else:
        raise ValueError(
            f"Unsupported alphabet runtime mode '{mode}'. "
            f"Must be one of {SUPPORTED_ALPHABET_MODES}."
        )


def validate_alphabet_checkpoint(checkpoint_path: Union[str, Path]) -> Tuple[bool, Optional[str]]:
    """Validate that an alphabet model checkpoint file exists and has a valid state dict."""
    p = Path(checkpoint_path)
    if not p.exists():
        return False, f"Checkpoint not found at: {p}"
    try:
        import torch
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        if "model_state_dict" not in ckpt:
            return False, f"Checkpoint missing 'model_state_dict': {p}"
        return True, None
    except Exception as e:
        return False, f"Failed to load or parse checkpoint {p}: {e}"


@dataclass
class StaticModelConfig:
    """Hyperparameters for the Static Alphanumeric Classifier (MLP)."""
    input_dim: int = 126
    use_presence_mask: bool = True
    mask_dim: int = 2
    hidden_dims: Tuple[int, ...] = (96, 64)
    dropout_rate: float = 0.25
    use_layer_norm: bool = True
    num_classes: int = 34

    @property
    def total_input_dim(self) -> int:
        return self.input_dim + (self.mask_dim if self.use_presence_mask else 0)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StaticModelConfig":
        valid_keys = {"input_dim", "use_presence_mask", "mask_dim", "hidden_dims", "dropout_rate", "use_layer_norm", "num_classes"}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        if "hidden_dims" in filtered and isinstance(filtered["hidden_dims"], list):
            filtered["hidden_dims"] = tuple(filtered["hidden_dims"])
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["total_input_dim"] = self.total_input_dim
        return d


@dataclass
class AugmentationConfig:
    """Training-only data augmentation settings. Strictly disabled on val/test."""
    enable_jitter: bool = True
    jitter_std: float = 0.005
    enable_scaling: bool = True
    scale_range: Tuple[float, float] = (0.95, 1.05)
    enable_rotation: bool = True
    max_rotation_deg: float = 10.0
    enable_mirroring: bool = False  # Strictly False unless independently certified

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StaticTrainConfig:
    """Training configuration for the static alphanumeric model."""
    batch_size: int = 16
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    max_epochs: int = 120
    patience: int = 20
    seed: int = 42
    scheduler_type: str = "cosine"
    min_lr: float = 1e-5
    model_config: StaticModelConfig = field(default_factory=StaticModelConfig)
    aug_config: AugmentationConfig = field(default_factory=AugmentationConfig)
    checkpoint_dir: str = str(DEFAULT_CHECKPOINT_DIR)
    manifest_path: str = str(DEFAULT_MANIFEST_PATH)
    processed_dir: str = str(DEFAULT_PROCESSED_DIR)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "seed": self.seed,
            "scheduler_type": self.scheduler_type,
            "min_lr": self.min_lr,
            "model_config": self.model_config.to_dict(),
            "aug_config": self.aug_config.to_dict(),
            "checkpoint_dir": self.checkpoint_dir,
            "manifest_path": self.manifest_path,
            "processed_dir": self.processed_dir,
        }


@dataclass
class DynamicDTWConfig:
    """Configuration for Dynamic Time Warping (DTW) trajectory-based J/Z classifier."""
    distance_metric: str = "euclidean"
    use_presence_mask: bool = True
    feature_dim: int = 126
    subsample_factor: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
