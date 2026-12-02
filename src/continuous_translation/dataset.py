"""SignBridge AI — Continuous Dataset & Tokenizer.

Implements WordLevelTokenizer and ContinuousSignDataset with temporal padding collator
for continuous sign language to English translation.
"""

from collections import Counter
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from torch.utils.data import DataLoader, Dataset

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig
from SignBridgeAI.src.continuous_translation.feature_extractor import ContinuousFeatureExtractor
from SignBridgeAI.src.conversational.governance import (
    GovernanceRegistry,
    ManifestGovernanceReport,
    build_derived_feature_provenance,
)


class WordTokenizer:
    """Word-level English tokenizer for sign language translation."""

    PAD_TOKEN = "<pad>"
    SOS_TOKEN = "<sos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"

    PAD_ID = 0
    SOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3

    def __init__(self, max_vocab_size: int = 5000, min_freq: int = 1):
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {
            self.PAD_TOKEN: self.PAD_ID,
            self.SOS_TOKEN: self.SOS_ID,
            self.EOS_TOKEN: self.EOS_ID,
            self.UNK_TOKEN: self.UNK_ID,
        }
        self.idx2word: Dict[int, str] = {idx: word for word, idx in self.word2idx.items()}

    def __len__(self) -> int:
        return len(self.word2idx)

    @staticmethod
    def clean_text(text: str) -> List[str]:
        """Normalize punctuation and split into lowercase words."""
        text = text.lower().strip()
        # Separate punctuation into individual tokens
        text = re.sub(r"([?.!,;:\"])", r" \1 ", text)
        words = [w.strip() for w in text.split() if w.strip()]
        return words

    def build_vocab(self, texts: List[str]) -> None:
        """Construct vocabulary from a list of sentence strings."""
        counter: Counter = Counter()
        for t in texts:
            if isinstance(t, str):
                counter.update(self.clean_text(t))

        # Sort by frequency
        most_common = counter.most_common(self.max_vocab_size - len(self.word2idx))
        for word, freq in most_common:
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Convert English sentence to list of token IDs."""
        words = self.clean_text(text) if isinstance(text, str) else []
        ids = [self.word2idx.get(w, self.UNK_ID) for w in words]
        if add_special_tokens:
            ids = [self.SOS_ID] + ids + [self.EOS_ID]
        return ids

    def decode(self, token_ids: List[int], remove_special_tokens: bool = True) -> str:
        """Convert token IDs back to a readable English sentence."""
        words = []
        for tid in token_ids:
            if remove_special_tokens and tid in (self.PAD_ID, self.SOS_ID):
                continue
            if remove_special_tokens and tid == self.EOS_ID:
                break
            words.append(self.idx2word.get(tid, self.UNK_TOKEN))

        # Reconstruct sentence with basic punctuation spacing
        sentence = " ".join(words)
        sentence = re.sub(r"\s+([?.!,;:])", r"\1", sentence)
        return sentence.strip().capitalize()

    def save(self, file_path: Union[str, Path]) -> None:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"word2idx": self.word2idx}, f, indent=2)

    @classmethod
    def load(cls, file_path: Union[str, Path]) -> "WordTokenizer":
        path = Path(file_path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.word2idx = data["word2idx"]
        tok.idx2word = {int(idx): word for word, idx in tok.word2idx.items()}
        return tok


class SentencePieceTokenizer:
    """Subword BPE tokenizer using SentencePiece."""

    PAD_TOKEN = "<pad>"
    SOS_TOKEN = "<sos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"

    PAD_ID = 0
    SOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = Path(model_path) if model_path else None
        self.sp = spm.SentencePieceProcessor()
        if self.model_path is not None and self.model_path.exists():
            self.sp.load(str(self.model_path))

    def __len__(self) -> int:
        return len(self.sp) if self.sp else 0

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Convert text to list of BPE subword token IDs."""
        if not isinstance(text, str) or not text.strip():
            return [self.SOS_ID, self.EOS_ID] if add_special_tokens else []
        ids = self.sp.encode_as_ids(text.strip())
        if add_special_tokens:
            ids = [self.SOS_ID] + ids + [self.EOS_ID]
        return ids

    def decode(self, token_ids: List[int], remove_special_tokens: bool = True) -> str:
        """Convert token IDs back to a readable English sentence."""
        cleaned = []
        for tid in token_ids:
            if remove_special_tokens and tid in (self.PAD_ID, self.SOS_ID):
                continue
            if remove_special_tokens and tid == self.EOS_ID:
                break
            cleaned.append(int(tid))
        return self.sp.decode_ids(cleaned).strip()

    def save(self, file_path: Union[str, Path]) -> None:
        pass

    @classmethod
    def load(cls, file_path: Union[str, Path]) -> "SentencePieceTokenizer":
        p = Path(file_path)
        if p.suffix == ".json" or not p.exists():
            alt = p.with_suffix(".model")
            if alt.exists():
                p = alt
        return cls(model_path=p)


class ContinuousSignDataset(Dataset):
    """PyTorch Dataset loading paired continuous sign sequences and English sentences."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        tokenizer: Union[WordTokenizer, SentencePieceTokenizer],
        config: Optional[ContinuousTranslationConfig] = None,
        feature_extractor: Optional[ContinuousFeatureExtractor] = None,
        split: Optional[str] = None,
        cache_features: bool = True,
        enforce_governance: bool = False,
        target_task: str = "video_to_english_cslt",
        default_dataset_source: Optional[str] = None,
        governance_register_path: Optional[Union[str, Path]] = None,
        strict_governance: bool = False,
        checkpoint_id: str = "continuous_sign_dataset",
    ):
        self.config = config or ContinuousTranslationConfig()
        self.tokenizer = tokenizer
        self.extractor = feature_extractor or ContinuousFeatureExtractor(self.config)
        self.cache_features = cache_features
        self.enforce_governance = enforce_governance
        self.target_task = target_task
        self.registry: Optional[GovernanceRegistry] = None
        self.governance_report: Optional[ManifestGovernanceReport] = None

        # Filter by split if provided
        if split is not None:
            self.df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        else:
            self.df = manifest_df.reset_index(drop=True)

        raw_records = self.df.to_dict("records")
        if default_dataset_source:
            for r in raw_records:
                if not r.get("dataset_source") and not r.get("entry_id"):
                    r["dataset_source"] = default_dataset_source

        if enforce_governance:
            self.registry = GovernanceRegistry(register_path=governance_register_path)
            eligible_rows, report = self.registry.validate_manifest_for_release(
                raw_records,
                target_task=target_task,
                checkpoint_id=checkpoint_id,
                strict=strict_governance,
            )
            self.governance_report = report
            records_to_load = eligible_rows
        else:
            records_to_load = raw_records

        self.samples: List[Dict] = []
        for row in records_to_load:
            sample_id = str(row.get("id") or row.get("sample_id") or "")
            text = str(row.get("text", ""))
            pose_path = self.config.poses_dir / f"{sample_id}.pose"
            proc_path = self.config.processed_dir / f"{sample_id}.npy"

            # Check if either processed or raw pose exists
            if proc_path.exists() or pose_path.exists():
                derived_prov = {}
                if self.registry is not None and row.get("governance_entry_id"):
                    entry_id = str(row["governance_entry_id"])
                    dec = self.registry.evaluate_sample(row, target_task=self.target_task)
                    derived_prov = build_derived_feature_provenance(
                        sample_id=sample_id,
                        decision=dec,
                        register_entry=self.registry.get_entry(entry_id),
                        feature_path=str(proc_path),
                        face_free_verified=True,
                    )
                self.samples.append({
                    "id": sample_id,
                    "text": text,
                    "pose_path": pose_path,
                    "proc_path": proc_path,
                    "video_ref": str(row.get("video_ref", "")),
                    "split": str(row.get("split", "")),
                    "governance_entry_id": row.get("governance_entry_id", ""),
                    "non_commercial_only": bool(row.get("non_commercial_only", False)),
                    "canonical_source_video_key": row.get("canonical_source_video_key", ""),
                    "derived_feature_provenance": derived_prov,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, bool, Dict]]:
        item = self.samples[idx]
        sample_id = item["id"]
        text = item["text"]
        proc_path = item["proc_path"]
        pose_path = item["pose_path"]

        features = None
        # Try loading pre-extracted features
        if proc_path.exists():
            try:
                features = np.load(proc_path)
            except Exception:
                features = None

        # Fallback to extraction from .pose and caching
        if features is None and pose_path.exists():
            features = self.extractor.extract_from_pose_file(pose_path)
            if features is not None and self.cache_features:
                try:
                    np.save(proc_path, features)
                except Exception:
                    pass

        # If still None, generate dummy zero sequence for safety
        if features is None or len(features) == 0:
            features = np.zeros((10, self.config.input_feature_dim), dtype=np.float32)

        # Truncate if exceeds max_frames
        if len(features) > self.config.max_frames:
            features = features[: self.config.max_frames]

        feat_tensor = torch.tensor(features, dtype=torch.float32)
        target_ids = self.tokenizer.encode(text, add_special_tokens=True)
        if len(target_ids) > self.config.max_target_tokens:
            target_ids = target_ids[: self.config.max_target_tokens - 1] + [WordTokenizer.EOS_ID]
        target_tensor = torch.tensor(target_ids, dtype=torch.long)

        return {
            "id": sample_id,
            "features": feat_tensor,
            "target": target_tensor,
            "text": text,
            "length": feat_tensor.shape[0],
            "governance_entry_id": item.get("governance_entry_id", ""),
            "non_commercial_only": item.get("non_commercial_only", False),
            "derived_feature_provenance": item.get("derived_feature_provenance", {}),
        }


def collate_continuous_signs(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Pads variable-length continuous sign frames and text token sequences."""
    feat_tensors = [b["features"] for b in batch]
    target_tensors = [b["target"] for b in batch]
    lengths = [len(f) for f in feat_tensors]
    sample_ids = [b["id"] for b in batch]
    texts = [b["text"] for b in batch]

    # Pad features [B, max_T, D]
    max_feat_len = max(lengths)
    feature_dim = feat_tensors[0].shape[-1]
    padded_features = torch.zeros((len(batch), max_feat_len, feature_dim), dtype=torch.float32)
    feature_masks = torch.zeros((len(batch), max_feat_len), dtype=torch.bool)

    for i, feats in enumerate(feat_tensors):
        padded_features[i, : len(feats), :] = feats
        feature_masks[i, : len(feats)] = True

    # Pad targets [B, max_L]
    max_target_len = max(len(t) for t in target_tensors)
    padded_targets = torch.full((len(batch), max_target_len), fill_value=WordTokenizer.PAD_ID, dtype=torch.long)

    for i, tgts in enumerate(target_tensors):
        padded_targets[i, : len(tgts)] = tgts

    return {
        "features": padded_features,          # [B, T, D]
        "feature_mask": feature_masks,        # [B, T]
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "targets": padded_targets,            # [B, L]
        "ids": sample_ids,
        "texts": texts,
    }
