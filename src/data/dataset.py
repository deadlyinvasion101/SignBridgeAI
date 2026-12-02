"""SignBridge AI — PyTorch Dataset and DataLoader for Landmark Sequences.

Loads normalized skeleton landmark sequences (T=64, D=108) from datasets/processed/
using datasets/metadata/manifest_features.csv.
"""

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..features.augment import CoordinateAugmentor


class SignSequenceDataset(Dataset):
    """PyTorch Dataset for isolated sign landmark sequences."""

    def __init__(
        self,
        manifest_path: Union[str, Path],
        processed_dir: Union[str, Path],
        split: str = "train",
        augment: bool = False,
        augmentor: Optional[CoordinateAugmentor] = None,
        cache_in_memory: bool = True,
    ):
        """Initialize dataset for a given split ('train', 'val', or 'test')."""
        self.manifest_path = Path(manifest_path)
        self.processed_dir = Path(processed_dir)
        self.split = split.lower().strip()
        self.augment = augment and (self.split == "train")
        self.augmentor = augmentor or (CoordinateAugmentor() if self.augment else None)
        self.cache_in_memory = cache_in_memory

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Feature manifest not found: {self.manifest_path}")

        self.samples: List[Dict[str, Union[str, int]]] = []
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"].lower().strip() == self.split:
                    self.samples.append({
                        "npy_file": row["npy_file"],
                        "class_id": int(row["class_id"]),
                        "label": row["label"],
                        "gloss": row["gloss"],
                        "category": row["category"],
                    })

        if not self.samples:
            raise ValueError(f"No samples found for split '{self.split}' in {self.manifest_path}")

        # In-memory array cache for maximum throughput
        self._cache: Dict[int, np.ndarray] = {}
        if self.cache_in_memory:
            for idx in range(len(self.samples)):
                self._cache[idx] = self._load_file(idx)

    def _load_file(self, index: int) -> np.ndarray:
        entry = self.samples[index]
        file_path = self.processed_dir / entry["npy_file"]
        if not file_path.exists():
            raise FileNotFoundError(f"Missing feature file: {file_path}")
        arr = np.load(file_path).astype(np.float32)
        return arr

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cache_in_memory and index in self._cache:
            arr = self._cache[index].copy()
        else:
            arr = self._load_file(index)

        if self.augment and self.augmentor is not None:
            arr = self.augmentor(arr)

        tensor_x = torch.from_numpy(arr)  # Shape: (T=64, D=108), float32
        label_y = torch.tensor(self.samples[index]["class_id"], dtype=torch.long)

        return tensor_x, label_y

    def get_labels_distribution(self) -> Dict[int, int]:
        """Return counts of samples per class."""
        dist: Dict[int, int] = {}
        for s in self.samples:
            c = int(s["class_id"])
            dist[c] = dist.get(c, 0) + 1
        return dist


def create_dataloaders(
    manifest_path: Union[str, Path],
    processed_dir: Union[str, Path],
    batch_size: int = 32,
    num_workers: int = 0,
    augment_train: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create Train, Val, and Test DataLoaders."""
    manifest_p = Path(manifest_path)
    processed_p = Path(processed_dir)

    train_ds = SignSequenceDataset(
        manifest_p, processed_p, split="train", augment=augment_train
    )
    val_ds = SignSequenceDataset(
        manifest_p, processed_p, split="val", augment=False
    )
    test_ds = SignSequenceDataset(
        manifest_p, processed_p, split="test", augment=False
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, test_loader
