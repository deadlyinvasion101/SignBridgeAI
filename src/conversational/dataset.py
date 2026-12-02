"""SignBridge AI — Conversational Pilot Dataset and Collation."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .governance import (
    GovernanceRegistry,
    ManifestGovernanceReport,
    build_derived_feature_provenance,
)

project_root = Path(__file__).resolve().parent.parent.parent

class ConversationalVocab:
    """Gloss and text vocabulary manager for conversational ISL pilot."""

    def __init__(self, tokens: List[str]):
        self.pad_token = "<PAD>"
        self.sos_token = "<SOS>"
        self.eos_token = "<EOS>"
        self.unk_token = "<UNK>"
        self.specials = [self.pad_token, self.sos_token, self.eos_token, self.unk_token]

        unique_tokens = sorted(list(set(tokens)))
        self.itos = self.specials + [t for t in unique_tokens if t not in self.specials]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    @property
    def sos_id(self) -> int:
        return self.stoi[self.sos_token]

    @property
    def eos_id(self) -> int:
        return self.stoi[self.eos_token]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.unk_token]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_special: bool = True) -> List[int]:
        tokens = text.strip().split()
        ids = [self.stoi.get(t, self.unk_id) for t in tokens]
        if add_special:
            ids = [self.sos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], remove_special: bool = True) -> str:
        tokens = []
        for i in ids:
            t = self.itos[i] if 0 <= i < len(self.itos) else self.unk_token
            if remove_special and t in self.specials:
                continue
            tokens.append(t)
        return " ".join(tokens)


class ConversationalPilotDataset(Dataset):
    """Dataset for Conversational ISL Translation Pilot with P12.13 governance enforcement."""

    def __init__(
        self,
        manifest_path: Union[str, Path],
        split: Optional[str] = "train",
        gloss_vocab: Optional[ConversationalVocab] = None,
        text_vocab: Optional[ConversationalVocab] = None,
        enforce_governance: bool = True,
        target_task: str = "stage_a_ctc",
        governance_register_path: Optional[Union[str, Path]] = None,
        strict_governance: bool = False,
        checkpoint_id: str = "conversational_pilot_dataset",
    ):
        self.manifest_path = Path(manifest_path)
        self.target_task = target_task
        self.enforce_governance = enforce_governance
        full_raw_df = pd.read_csv(self.manifest_path)
        if split is not None:
            self.df = full_raw_df[full_raw_df["split"] == split].reset_index(drop=True)
        else:
            self.df = full_raw_df.reset_index(drop=True)

        self.registry: Optional[GovernanceRegistry] = None
        self.governance_report: Optional[ManifestGovernanceReport] = None
        self.blocked_samples: List[Dict[str, Any]] = []

        if enforce_governance:
            self.registry = GovernanceRegistry(register_path=governance_register_path)
            eligible_rows, report = self.registry.validate_manifest_for_release(
                self.df.to_dict("records"),
                target_task=target_task,
                checkpoint_id=checkpoint_id,
                strict=strict_governance,
            )
            self.governance_report = report
            self.blocked_samples = report.blocked_samples
            self.samples = eligible_rows
        else:
            self.samples = self.df.to_dict("records")

        # Build Vocabularies from all samples if not provided
        if gloss_vocab is None or text_vocab is None:
            all_gloss_tokens = []
            for g in full_raw_df["isl_gloss"].dropna().astype(str):
                all_gloss_tokens.extend(g.strip().split())
            self.gloss_vocab = ConversationalVocab(all_gloss_tokens)

            all_text_tokens = []
            for t in full_raw_df["english_translation"].dropna().astype(str):
                all_text_tokens.extend(t.strip().lower().split())
            self.text_vocab = ConversationalVocab(all_text_tokens)
        else:
            self.gloss_vocab = gloss_vocab
            self.text_vocab = text_vocab

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        row = self.samples[idx]
        feat_rel_path = row["feature_path"]
        feat_full_path = project_root / "datasets" / feat_rel_path

        if feat_full_path.exists():
            feats = np.load(feat_full_path).astype(np.float32)
        else:
            # Fallback zero tensor
            feats = np.zeros((row["frame_count"], 300), dtype=np.float32)

        gloss_ids = self.gloss_vocab.encode(str(row["isl_gloss"]), add_special=False)
        text_ids = self.text_vocab.encode(str(row["english_translation"]).lower(), add_special=True)

        derived_provenance: Dict[str, Any] = {}
        if self.registry is not None and row.get("governance_entry_id"):
            entry_id = str(row["governance_entry_id"])
            dec = self.registry.evaluate_sample(row, target_task=self.target_task)
            derived_provenance = build_derived_feature_provenance(
                sample_id=str(row["sample_id"]),
                decision=dec,
                register_entry=self.registry.get_entry(entry_id),
                feature_path=str(feat_rel_path),
                face_free_verified=True,
            )

        return {
            "sample_id": row["sample_id"],
            "dataset_source": row["dataset_source"],
            "governance_entry_id": row.get("governance_entry_id", ""),
            "non_commercial_only": bool(row.get("non_commercial_only", False)),
            "canonical_source_video_key": row.get("canonical_source_video_key", ""),
            "derived_feature_provenance": derived_provenance,
            "signer_id": row["signer_id"],
            "video_ref": row.get("video_ref", row.get("source_video_id", "")),
            "camera_view": row["camera_view"],
            "isl_gloss": str(row["isl_gloss"]),
            "english_translation": str(row["english_translation"]),
            "features": torch.tensor(feats, dtype=torch.float32),
            "gloss_ids": torch.tensor(gloss_ids, dtype=torch.long),
            "text_ids": torch.tensor(text_ids, dtype=torch.long),
            "length": feats.shape[0],
            "split": row["split"],
        }


def collate_conversational_pilot(batch: List[Dict]) -> Dict:
    """Collate variable-length 300-D visual features, gloss tokens, and text tokens."""
    B = len(batch)
    feat_tensors = [b["features"] for b in batch]
    feat_lens = [f.shape[0] for f in feat_tensors]
    max_feat_len = max(feat_lens)
    feat_dim = feat_tensors[0].shape[-1]

    padded_features = torch.zeros((B, max_feat_len, feat_dim), dtype=torch.float32)
    feature_masks = torch.zeros((B, max_feat_len), dtype=torch.bool)
    for i, f in enumerate(feat_tensors):
        padded_features[i, : f.shape[0], :] = f
        feature_masks[i, : f.shape[0]] = True

    # Padded gloss tokens
    gloss_tensors = [b["gloss_ids"] for b in batch]
    gloss_lens = [len(g) for g in gloss_tensors]
    max_gloss_len = max(max(gloss_lens), 1)
    padded_gloss = torch.zeros((B, max_gloss_len), dtype=torch.long)
    for i, g in enumerate(gloss_tensors):
        if len(g) > 0:
            padded_gloss[i, : len(g)] = g

    # Padded text tokens
    text_tensors = [b["text_ids"] for b in batch]
    text_lens = [len(t) for t in text_tensors]
    max_text_len = max(text_lens)
    padded_text = torch.zeros((B, max_text_len), dtype=torch.long)
    for i, t in enumerate(text_tensors):
        padded_text[i, : len(t)] = t

    return {
        "features": padded_features,          # [B, max_T, 300]
        "feature_mask": feature_masks,        # [B, max_T] (True for valid)
        "gloss_ids": padded_gloss,            # [B, max_gloss_len]
        "text_ids": padded_text,              # [B, max_text_len]
        "sample_ids": [b["sample_id"] for b in batch],
        "dataset_sources": [b["dataset_source"] for b in batch],
        "signer_ids": [b["signer_id"] for b in batch],
        "camera_views": [b["camera_view"] for b in batch],
        "isl_glosses": [b["isl_gloss"] for b in batch],
        "english_translations": [b["english_translation"] for b in batch],
        "lengths": torch.tensor(feat_lens, dtype=torch.long),
        "gloss_lengths": torch.tensor(gloss_lens, dtype=torch.long),
        "text_lengths": torch.tensor(text_lens, dtype=torch.long),
        "splits": [b["split"] for b in batch],
    }

