"""SignBridge AI — SignCLIP Dataset & Source-Video Aware Sampler.

Handles loading of 300-D continuous ISL pose sequences alongside precomputed
384-D all-MiniLM-L6-v2 text embeddings with source-video diversity batching.
"""

from collections import defaultdict
from pathlib import Path
import random
from typing import Dict, Iterator, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from SignBridgeAI.src.continuous_translation.feature_extractor import ContinuousFeatureExtractor
from SignBridgeAI.src.sign_clip.config import SignCLIPConfig


class SignCLIPDataset(Dataset):
    """Dataset serving paired 300-D visual pose sequences and precomputed 384-D text embeddings."""

    def __init__(
        self,
        config: SignCLIPConfig,
        split: str = "train",
        cache_features: bool = True,
    ):
        self.config = config
        self.split = split
        self.cache_features = cache_features
        self.extractor = ContinuousFeatureExtractor()

        # 1. Load Manifest
        df = pd.read_csv(config.manifest_path)
        self.df = df[df["split"] == split].copy().reset_index(drop=True)

        # 2. Load Precomputed Text Embeddings
        emb_file = config.embeddings_dir / f"{split}_embeddings.pt"
        if not emb_file.exists():
            raise FileNotFoundError(
                f"Precomputed text embeddings missing: {emb_file}. "
                f"Run scripts/precompute_text_embeddings.py first!"
            )
        emb_data = torch.load(emb_file, map_location="cpu", weights_only=False)
        self.id_to_emb: Dict[str, torch.Tensor] = {
            sid: emb for sid, emb in zip(emb_data["ids"], emb_data["embeddings"])
        }

        # 3. Build sample list
        self.samples: List[Dict] = []
        for _, row in self.df.iterrows():
            sid = str(row["id"])
            if sid in self.id_to_emb:
                self.samples.append({
                    "id": sid,
                    "text": str(row.get("text", "")),
                    "video_ref": str(row.get("video_ref", "")),
                    "proc_path": config.processed_dir / f"{sid}.npy",
                    "pose_path": config.poses_dir / f"{sid}.pose",
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str]]:
        item = self.samples[idx]
        sid = item["id"]
        text = item["text"]
        v_ref = item["video_ref"]
        proc_path = item["proc_path"]
        pose_path = item["pose_path"]

        features = None
        if proc_path.exists():
            try:
                features = np.load(proc_path)
            except Exception:
                features = None

        if features is None and pose_path.exists():
            features = self.extractor.extract_from_pose_file(pose_path)
            if features is not None and self.cache_features:
                try:
                    np.save(proc_path, features)
                except Exception:
                    pass

        if features is None or len(features) == 0:
            features = np.zeros((10, self.config.input_feature_dim), dtype=np.float32)

        if len(features) > self.config.max_frames:
            features = features[: self.config.max_frames]

        feat_tensor = torch.tensor(features, dtype=torch.float32)
        text_emb = self.id_to_emb[sid].float()

        return {
            "id": sid,
            "features": feat_tensor,       # [T, 300]
            "text_embedding": text_emb,    # [384]
            "text": text,
            "video_ref": v_ref,
            "length": feat_tensor.shape[0],
        }


def collate_sign_clip(batch: List[Dict]) -> Dict[str, Union[torch.Tensor, List[str]]]:
    """Collate variable-length feature sequences and text embeddings."""
    feat_tensors = [b["features"] for b in batch]
    lengths = [len(f) for f in feat_tensors]
    max_len = max(lengths)
    feat_dim = feat_tensors[0].shape[-1]
    B = len(batch)

    padded_features = torch.zeros((B, max_len, feat_dim), dtype=torch.float32)
    feature_masks = torch.zeros((B, max_len), dtype=torch.bool)

    for i, f in enumerate(feat_tensors):
        padded_features[i, : len(f), :] = f
        feature_masks[i, : len(f)] = True

    text_embeddings = torch.stack([b["text_embedding"] for b in batch], dim=0)

    return {
        "features": padded_features,          # [B, max_T, 300]
        "feature_mask": feature_masks,        # [B, max_T] (True for valid)
        "text_embeddings": text_embeddings,   # [B, 384]
        "texts": [b["text"] for b in batch],
        "video_refs": [b["video_ref"] for b in batch],
        "ids": [b["id"] for b in batch],
        "lengths": torch.tensor(lengths, dtype=torch.long),
    }


class SourceVideoAwareBatchSampler(Sampler[List[int]]):
    """Batch sampler that enforces at most 1 clip per unique source video per batch where possible."""

    def __init__(self, dataset: SignCLIPDataset, batch_size: int, shuffle: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Group indices by video_ref
        self.vref_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, sample in enumerate(dataset.samples):
            self.vref_to_indices[sample["video_ref"]].append(idx)

        self.num_samples = len(dataset)

    def __iter__(self) -> Iterator[List[int]]:
        # Clone index pools
        pools = {v: list(indices) for v, indices in self.vref_to_indices.items()}
        if self.shuffle:
            for v in pools:
                random.shuffle(pools[v])

        v_refs = list(pools.keys())
        if self.shuffle:
            random.shuffle(v_refs)

        # Draw batches ensuring source-video diversity
        while True:
            active_v_refs = [v for v in v_refs if len(pools[v]) > 0]
            if len(active_v_refs) == 0:
                break

            if self.shuffle:
                random.shuffle(active_v_refs)

            batch_v_refs = active_v_refs[: self.batch_size]
            batch_indices = [pools[v].pop() for v in batch_v_refs]

            # If we don't have enough distinct videos, top up from remaining pools
            if len(batch_indices) < self.batch_size:
                rem_pools = [v for v in v_refs if len(pools[v]) > 0]
                while len(batch_indices) < self.batch_size and len(rem_pools) > 0:
                    v = rem_pools.pop(0)
                    batch_indices.append(pools[v].pop())
                    if len(pools[v]) > 0:
                        rem_pools.append(v)

            yield batch_indices

    def __len__(self) -> int:
        return (self.num_samples + self.batch_size - 1) // self.batch_size


class GroupAwareBatchSampler(Sampler[List[int]]):
    """Batch sampler that samples pairs/groups of K clips per broadcast video.

    Ensures each batch contains both co-broadcast clips (to allow group-aware soft-positive
    contrastive alignment without false negative penalization) alongside clips from diverse
    other broadcasts (enforcing distinct cross-broadcast discrimination).
    """

    def __init__(
        self,
        dataset: SignCLIPDataset,
        batch_size: int = 32,
        clips_per_video: int = 2,
        shuffle: bool = True,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.clips_per_video = max(1, clips_per_video)
        self.shuffle = shuffle

        self.vref_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, sample in enumerate(dataset.samples):
            self.vref_to_indices[sample["video_ref"]].append(idx)

        self.num_samples = len(dataset)

    def __iter__(self) -> Iterator[List[int]]:
        pools = {v: list(indices) for v, indices in self.vref_to_indices.items()}
        if self.shuffle:
            for v in pools:
                random.shuffle(pools[v])

        v_refs = list(pools.keys())
        if self.shuffle:
            random.shuffle(v_refs)

        while True:
            active_v_refs = [v for v in v_refs if len(pools[v]) > 0]
            if len(active_v_refs) == 0:
                break

            if self.shuffle:
                random.shuffle(active_v_refs)

            batch_indices = []
            for v in active_v_refs:
                k = min(self.clips_per_video, len(pools[v]))
                for _ in range(k):
                    batch_indices.append(pools[v].pop())
                if len(batch_indices) >= self.batch_size:
                    break

            if len(batch_indices) == 0:
                break

            yield batch_indices

    def __len__(self) -> int:
        return (self.num_samples + self.batch_size - 1) // self.batch_size

