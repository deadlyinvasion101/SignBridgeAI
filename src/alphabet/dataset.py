"""PyTorch Dataset and DataLoader constructors for ISL Alphanumeric Recognition."""

import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_WORKSPACE_ROOT = _PROJECT_ROOT.parent

for _p in [str(_WORKSPACE_ROOT), str(_PROJECT_ROOT), str(_HERE.parent)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .config import AugmentationConfig, StaticTrainConfig, PROJECT_ROOT
    from .labels import is_static_class, label_to_static_index, canonicalize_label
except (ImportError, ValueError):
    try:
        from src.alphabet.config import AugmentationConfig, StaticTrainConfig, PROJECT_ROOT
        from src.alphabet.labels import is_static_class, label_to_static_index, canonicalize_label
    except (ImportError, ValueError):
        from SignBridgeAI.src.alphabet.config import AugmentationConfig, StaticTrainConfig, PROJECT_ROOT
        from SignBridgeAI.src.alphabet.labels import is_static_class, label_to_static_index, canonicalize_label


def apply_training_augmentation(
    feature: np.ndarray,
    mask: np.ndarray,
    aug_config: AugmentationConfig,
    rng: Optional[np.random.RandomState] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply safe coordinate augmentations to static hand landmarks.

    Preserves wrist landmark at origin (0, 0, 0) for active hands.
    Strictly preserves presence mask and left/right hand separation.
    """
    if rng is None:
        rng = np.random.RandomState()

    aug_feat = feature.copy()

    # 1. Coordinate Jitter
    if aug_config.enable_jitter and aug_config.jitter_std > 0:
        noise = rng.normal(0, aug_config.jitter_std, size=aug_feat.shape).astype(np.float32)
        aug_feat += noise
        # Re-zero wrist landmarks (indices 0..2 for left, 63..65 for right)
        if mask[0] > 0.5:
            aug_feat[0:3] = 0.0
        else:
            aug_feat[0:63] = 0.0
        if mask[1] > 0.5:
            aug_feat[63:66] = 0.0
        else:
            aug_feat[63:126] = 0.0

    # 2. Scaling
    if aug_config.enable_scaling:
        scale = float(rng.uniform(aug_config.scale_range[0], aug_config.scale_range[1]))
        aug_feat *= scale

    # 3. In-Plane 2D Rotation (around wrist origin (0, 0))
    if aug_config.enable_rotation and aug_config.max_rotation_deg > 0:
        angle_deg = float(rng.uniform(-aug_config.max_rotation_deg, aug_config.max_rotation_deg))
        rad = math.radians(angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)

        reshaped = aug_feat.reshape(2, 21, 3)
        for h_idx in range(2):
            if mask[h_idx] > 0.5:
                x = reshaped[h_idx, :, 0].copy()
                y = reshaped[h_idx, :, 1].copy()
                reshaped[h_idx, :, 0] = x * cos_a - y * sin_a
                reshaped[h_idx, :, 1] = x * sin_a + y * cos_a
        aug_feat = reshaped.flatten()

    return aug_feat.astype(np.float32), mask.astype(np.float32)


class AlphabetStaticDataset(Dataset):
    """PyTorch Dataset loading pre-extracted static ISL alphanumeric features.

    Loads 126-D hand landmarks + 2-D presence mask.
    Enforces strict split isolation (Signers 1-4 train, Signer 5 val, Signer 6 test).
    Filters out dynamic letters (J and Z) from the static classifier.
    """

    def __init__(
        self,
        manifest_path: Union[str, Path] = None,
        base_dir: Union[str, Path] = None,
        split: str = "train",
        aug_config: Optional[AugmentationConfig] = None,
        seed: int = 42,
    ):
        self.base_dir = Path(base_dir) if base_dir else PROJECT_ROOT
        self.manifest_path = Path(manifest_path) if manifest_path else (self.base_dir / "datasets" / "metadata" / "manifest_alphabet_features.csv")
        self.split = str(split).lower()
        self.is_train = (self.split == "train")
        self.aug_config = aug_config if (self.is_train and aug_config is not None) else None
        self.rng = np.random.RandomState(seed)

        self.samples: List[Dict[str, Any]] = []
        self._load_and_filter_manifest()

    def _load_and_filter_manifest(self):
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 1. Filter out missing raw files
                if row.get("extraction_status") == "MISSING_RAW_FILE":
                    continue
                # 2. Strict split match
                if row.get("dataset_split", "").lower() != self.split:
                    continue
                # 3. Modality: static only
                if row.get("modality") != "static_image":
                    continue
                # 4. Strict absence of VIIT
                if row.get("original_dataset") != "ISLAN":
                    continue
                # 5. Static class check (A-I, K-Y, 0-9; strictly excludes J and Z)
                raw_label = row.get("canonical_label", "")
                if not is_static_class(raw_label):
                    continue

                feat_rel = row.get("processed_feature_path", "")
                feat_path = self.base_dir / feat_rel
                mask_path = feat_path.parent / f"{feat_path.stem}_mask.npy"

                if not feat_path.exists() or not mask_path.exists():
                    continue

                label_idx = label_to_static_index(raw_label)
                canon_label = canonicalize_label(raw_label)

                self.samples.append({
                    "sample_id": row.get("sample_id", ""),
                    "signer_id": row.get("signer_id", ""),
                    "canonical_label": canon_label,
                    "label_idx": label_idx,
                    "feature_path": feat_path,
                    "mask_path": mask_path,
                    "original_dataset": row.get("original_dataset", ""),
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        feat = np.load(item["feature_path"]).astype(np.float32)
        mask = np.load(item["mask_path"]).astype(np.float32)

        # Apply augmentation only during training
        if self.is_train and self.aug_config is not None:
            feat, mask = apply_training_augmentation(feat, mask, self.aug_config, self.rng)

        # Concatenate 126-D features + 2-D presence mask = 128-D input vector
        combined_input = np.concatenate([feat, mask], axis=0).astype(np.float32)

        return {
            "input": torch.from_numpy(combined_input),
            "feature": torch.from_numpy(feat),
            "mask": torch.from_numpy(mask),
            "label_idx": torch.tensor(item["label_idx"], dtype=torch.long),
            "canonical_label": item["canonical_label"],
            "signer_id": item["signer_id"],
            "sample_id": item["sample_id"],
        }


def create_alphabet_dataloaders(
    config: StaticTrainConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Construct deterministic PyTorch DataLoaders for train, val, and test splits."""
    train_ds = AlphabetStaticDataset(
        manifest_path=config.manifest_path,
        base_dir=PROJECT_ROOT,
        split="train",
        aug_config=config.aug_config,
        seed=config.seed,
    )

    val_ds = AlphabetStaticDataset(
        manifest_path=config.manifest_path,
        base_dir=PROJECT_ROOT,
        split="validation",
        aug_config=None,  # Strictly NO augmentation on validation
        seed=config.seed + 1,
    )

    test_ds = AlphabetStaticDataset(
        manifest_path=config.manifest_path,
        base_dir=PROJECT_ROOT,
        split="test",
        aug_config=None,  # Strictly NO augmentation on test
        seed=config.seed + 2,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
    )

    return train_loader, val_loader, test_loader
