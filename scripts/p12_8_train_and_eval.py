"""SignBridge AI — Phase 12.8 Repaired Masked BiGRU-CTC Training & Four-Regime Evaluation.

Controlled baseline experiment:
- Uses V1 features (datasets/processed/conversational/ & conversational_v1_corrected/) so that
  the padding/masking & BiGRU architectural fixes are evaluated independently of normalization V2.
- Fits vocabulary strictly on corrected training partition without <UNK> targets.
- Trains MaskedBiGRUCTCModel (Linear 300->128 + LayerNorm + Mask + Conv1d(k=5,s=2,p=2)
  + LayerNorm + ReLU + Dropout(0.2) + 2L Packed BiGRU(128) + Linear(256->V)).
- Early stopping strictly on primary CSLTR validation regime (signer 6, 0% OOV).
- Evaluates deterministically (shuffle=False) across all 4 regimes + frame-level emission audit.
- Artifacts saved exclusively under checkpoints/experimental/conversational_stage_a_p12_8/ & logs/.
"""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.conversational.models import MaskedBiGRUCTCModel
from SignBridgeAI.src.conversational.p12_8_vocab import (
    StageACleanGlossVocab,
    strip_raw_gloss_tokens,
)

CKPT_DIR = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_8"
LOGS_DIR = PROJECT_ROOT / "logs"
MANIFEST_PATH = PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest_p12_8.csv"
VOCAB_PATH = CKPT_DIR / "stage_a_gloss_vocab.json"

PROTECTED_CHECKPOINTS = {
    "checkpoints/best.pt": "a34dd82261ff0b1076ae03118a13a951f4de647679326113e5ec69d5193ae721",
    "checkpoints/phase2_alphabet/best_alphabet_mlp.pt": "77bd5f0435238b1b7e371645ed3f8462b1c11989ad814a07bb60a2ee82df1860",
    "checkpoints/experimental/conversational_stage_a/stage_a_best.pt": "cd6962e8131142f8be35f725e96421f3b9a8debe34c67457f2d1ff09b12f3886",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_protected_checkpoints() -> Dict[str, str]:
    out = {}
    for rel, expected in PROTECTED_CHECKPOINTS.items():
        actual = sha256_file(PROJECT_ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"Protected checkpoint hash mismatch for {rel}: {actual} != {expected}")
        out[rel] = actual
    return out


def levenshtein_tokens(ref: List[str], hyp: List[str]) -> int:
    """Compute exact token-level Levenshtein edit distance."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


# ==============================================================================
# Dataset & Collation (P12.8)
# ==============================================================================
class StageAP128Dataset(Dataset):
    """Dataset for P12.8 Stage A supporting split, dataset-source, and in-vocab filters."""

    def __init__(
        self,
        manifest_path: Path,
        split: str,
        vocab: StageACleanGlossVocab,
        dataset_source: Optional[str] = None,
        require_in_vocab_for_ctc: bool = False,
        feature_col: str = "feature_path_v1",
    ):
        df = pd.read_csv(manifest_path)
        mask = (df["split"] == split) & (df["is_ctc_valid"] == True)
        if dataset_source is not None:
            mask = mask & (df["dataset_source"] == dataset_source)
        if require_in_vocab_for_ctc:
            mask = mask & (df["ctc_loss_eligible"] == True)

        self.df = df[mask].reset_index(drop=True)
        self.vocab = vocab
        self.feature_col = feature_col
        self.require_in_vocab_for_ctc = require_in_vocab_for_ctc
        self.samples = self.df.to_dict("records")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        row = self.samples[idx]
        feats = np.load(PROJECT_ROOT / "datasets" / row[self.feature_col]).astype(np.float32)

        canon_str = str(row["isl_gloss_canonical"])
        raw_str = str(row["isl_gloss_raw"])
        canon_tokens = strip_raw_gloss_tokens(canon_str)
        raw_tokens = strip_raw_gloss_tokens(raw_str)
        oov_audit = self.vocab.audit_oov(canon_tokens)

        if self.require_in_vocab_for_ctc:
            # Strict guard: never allow OOV tokens into supervised/validation CTC targets
            gloss_ids = self.vocab.encode_strict(canon_tokens)
        elif oov_audit["all_in_vocab"]:
            gloss_ids = self.vocab.encode_strict(canon_tokens)
        else:
            # Eval-only placeholder when sequence contains OOV (never passed to CTC loss!)
            gloss_ids = []

        return {
            "sample_id": row["sample_id"],
            "dataset_source": row["dataset_source"],
            "signer_id": row["signer_id"],
            "camera_view": row["camera_view"],
            "sentence_id": row["sentence_id"],
            "split": row["split"],
            "isl_gloss_raw": raw_str,
            "isl_gloss_canonical": canon_str,
            "raw_tokens": raw_tokens,
            "canon_tokens": canon_tokens,
            "oov_tokens": oov_audit["oov_tokens"],
            "oov_count": int(oov_audit["oov_count"]),
            "ctc_loss_eligible": bool(oov_audit["all_in_vocab"]),
            "features": torch.tensor(feats, dtype=torch.float32),
            "feature_length": int(feats.shape[0]),
            "gloss_ids": torch.tensor(gloss_ids, dtype=torch.long),
            "gloss_length": len(gloss_ids),
        }


def collate_stage_a_p12_8(batch: List[Dict]) -> Dict:
    """Pad features with exact zero vectors and track true unpadded lengths."""
    B = len(batch)
    feat_lens = torch.tensor([b["feature_length"] for b in batch], dtype=torch.long)
    max_T = int(feat_lens.max().item())

    padded_feats = torch.zeros((B, max_T, 300), dtype=torch.float32)
    feat_mask = torch.zeros((B, max_T), dtype=torch.bool)
    for i, b in enumerate(batch):
        f = b["features"]
        padded_feats[i, : f.shape[0], :] = f
        feat_mask[i, : f.shape[0]] = True

    gloss_lens = torch.tensor([b["gloss_length"] for b in batch], dtype=torch.long)
    max_L = max(int(gloss_lens.max().item()), 1)
    padded_gloss = torch.zeros((B, max_L), dtype=torch.long)
    for i, b in enumerate(batch):
        g = b["gloss_ids"]
        if len(g) > 0:
            padded_gloss[i, : len(g)] = g

    return {
        "features": padded_feats,
        "feature_lengths": feat_lens,
        "feature_mask": feat_mask,
        "gloss_ids": padded_gloss,
        "gloss_lengths": gloss_lens,
        "sample_ids": [b["sample_id"] for b in batch],
        "dataset_sources": [b["dataset_source"] for b in batch],
        "signer_ids": [b["signer_id"] for b in batch],
        "camera_views": [b["camera_view"] for b in batch],
        "sentence_ids": [b["sentence_id"] for b in batch],
        "isl_gloss_raws": [b["isl_gloss_raw"] for b in batch],
        "isl_gloss_canonicals": [b["isl_gloss_canonical"] for b in batch],
        "raw_tokens": [b["raw_tokens"] for b in batch],
        "canon_tokens": [b["canon_tokens"] for b in batch],
        "oov_tokens": [b["oov_tokens"] for b in batch],
        "oov_counts": [b["oov_count"] for b in batch],
        "ctc_loss_eligible": [b["ctc_loss_eligible"] for b in batch],
    }


# ==============================================================================
# Evaluation Across Any Regime (Deterministic shuffle=False)
# ==============================================================================
@torch.no_grad()
def evaluate_regime(
    model: MaskedBiGRUCTCModel,
    loader: DataLoader,
    vocab: StageACleanGlossVocab,
    device: torch.device,
    regime_name: str,
) -> Dict:
    model.eval()
    ctc_none = nn.CTCLoss(blank=vocab.blank_id, reduction="none", zero_infinity=False)

    ctc_loss_sum = 0.0
    ctc_eligible_count = 0

    total_samples = 0
    total_ref_tokens = 0
    total_raw_ref_tokens = 0
    total_edits_canon = 0
    total_edits_raw = 0
    exact_matches_canon = 0
    exact_matches_raw = 0

    all_ref_tokens: List[str] = []
    all_oov_tokens: List[str] = []
    seqs_with_oov = 0

    pred_lengths: List[int] = []
    empty_preds = 0
    pred_token_counter: Counter = Counter()
    pred_seq_counter: Counter = Counter()
    confidences: List[float] = []
    abstained_count = 0

    # Frame-level emission telemetry
    total_valid_out_frames = 0
    total_blank_frames = 0
    total_nonblank_frames = 0
    nonblank_at_t0 = 0
    nonblank_at_interior = 0
    nonblank_at_last = 0
    blank_softmax_probs: List[float] = []

    predictions_list = []

    for batch in loader:
        feats = batch["features"].to(device)
        f_lens = batch["feature_lengths"].to(device)
        mask = batch["feature_mask"].to(device)

        log_probs, logits = model(feats, f_lens, mask)
        eff_lens = model.get_subsampled_lengths(f_lens)
        decoded_batch = model.decode_greedy(logits, f_lens, vocab)

        B = feats.size(0)
        # Compute CTC loss ONLY for ctc_loss_eligible (in-vocabulary) samples
        eligible_idx = [i for i in range(B) if batch["ctc_loss_eligible"][i]]
        if eligible_idx:
            el_cpu = torch.tensor(eligible_idx, dtype=torch.long)
            el_dev = el_cpu.to(device)
            lp_sub = log_probs[:, el_dev, :]
            tgt_sub = batch["gloss_ids"][el_cpu].to(device)
            in_len_sub = eff_lens[el_dev]
            tgt_len_sub = batch["gloss_lengths"][el_cpu].to(device)
            losses_sub = ctc_none(lp_sub, tgt_sub, in_len_sub, tgt_len_sub)
            for l_val in losses_sub.tolist():
                if not np.isfinite(l_val):
                    raise RuntimeError(f"Non-finite CTC loss in {regime_name}: {l_val}")
                ctc_loss_sum += float(l_val)
                ctc_eligible_count += 1

        for b in range(B):
            total_samples += 1
            pred_str = decoded_batch[b]["gloss"]
            pred_tokens = pred_str.split() if pred_str else []
            canon_tokens = batch["canon_tokens"][b]
            raw_tokens = batch["raw_tokens"][b]

            ed_canon = levenshtein_tokens(canon_tokens, pred_tokens)
            ed_raw = levenshtein_tokens(raw_tokens, pred_tokens)
            em_canon = pred_tokens == canon_tokens
            em_raw = pred_tokens == raw_tokens

            total_edits_canon += ed_canon
            total_edits_raw += ed_raw
            total_ref_tokens += len(canon_tokens)
            total_raw_ref_tokens += len(raw_tokens)
            if em_canon:
                exact_matches_canon += 1
            if em_raw:
                exact_matches_raw += 1

            all_ref_tokens.extend(canon_tokens)
            all_oov_tokens.extend(batch["oov_tokens"][b])
            if batch["oov_counts"][b] > 0:
                seqs_with_oov += 1

            pred_lengths.append(len(pred_tokens))
            if len(pred_tokens) == 0:
                empty_preds += 1
            pred_token_counter.update(pred_tokens)
            pred_seq_counter[pred_str] += 1
            confidences.append(float(decoded_batch[b]["confidence"]))
            if decoded_batch[b]["abstained"]:
                abstained_count += 1

            valid_len = int(decoded_batch[b]["valid_out_len"])
            argmax_ids = decoded_batch[b]["argmax_ids"]
            probs_valid = F.softmax(logits[b, :valid_len, :], dim=-1)
            blank_softmax_probs.append(float(probs_valid[:, vocab.blank_id].mean().item()))

            sample_nonblank_positions = []
            for t_idx, tok in enumerate(argmax_ids):
                total_valid_out_frames += 1
                if tok == vocab.blank_id:
                    total_blank_frames += 1
                else:
                    total_nonblank_frames += 1
                    sample_nonblank_positions.append(t_idx)
                    if valid_len == 1 or t_idx == 0:
                        nonblank_at_t0 += 1
                    elif t_idx == valid_len - 1:
                        nonblank_at_last += 1
                    else:
                        nonblank_at_interior += 1

            predictions_list.append({
                "regime": regime_name,
                "sample_id": batch["sample_ids"][b],
                "dataset_source": batch["dataset_sources"][b],
                "signer_id": batch["signer_ids"][b],
                "camera_view": batch["camera_views"][b],
                "sentence_id": batch["sentence_ids"][b],
                "ref_gloss_raw": batch["isl_gloss_raws"][b],
                "ref_gloss_canonical": batch["isl_gloss_canonicals"][b],
                "pred_gloss": pred_str,
                "ref_len": len(canon_tokens),
                "pred_len": len(pred_tokens),
                "edit_distance_canonical": ed_canon,
                "edit_distance_raw": ed_raw,
                "exact_match_canonical": em_canon,
                "exact_match_raw": em_raw,
                "oov_count": batch["oov_counts"][b],
                "oov_tokens": ";".join(batch["oov_tokens"][b]),
                "confidence": decoded_batch[b]["confidence"],
                "abstained": decoded_batch[b]["abstained"],
                "valid_out_len": valid_len,
                "emission_frames": str(decoded_batch[b]["emission_frames"]),
                "nonblank_argmax_frames": str(sample_nonblank_positions),
            })

    mean_ctc_loss = round(ctc_loss_sum / ctc_eligible_count, 4) if ctc_eligible_count > 0 else None
    ter_canon = round(total_edits_canon / max(total_ref_tokens, 1) * 100.0, 2)
    ter_raw = round(total_edits_raw / max(total_raw_ref_tokens, 1) * 100.0, 2)
    em_canon_pct = round(exact_matches_canon / max(total_samples, 1) * 100.0, 2)
    em_raw_pct = round(exact_matches_raw / max(total_samples, 1) * 100.0, 2)

    uniq_ref = set(all_ref_tokens)
    in_vocab_ref = [t for t in all_ref_tokens if t in vocab.stoi]
    uniq_covered = [t for t in uniq_ref if t in vocab.stoi]
    oov_unique = sorted(set(all_oov_tokens))

    tot_pred_toks = sum(pred_token_counter.values())
    top_10 = pred_token_counter.most_common(10)
    top_1_share = round(top_10[0][1] / max(tot_pred_toks, 1) * 100.0, 2) if top_10 else 0.0
    top_5_share = round(sum(c for _, c in top_10[:5]) / max(tot_pred_toks, 1) * 100.0, 2) if top_10 else 0.0

    confs = np.array(confidences, dtype=np.float32) if confidences else np.array([0.0], dtype=np.float32)

    summary = {
        "regime": regime_name,
        "sample_count": total_samples,
        "ctc_loss_eligible_count": ctc_eligible_count,
        "ctc_loss": mean_ctc_loss,
        "ter_pct": ter_canon,
        "ter_raw_pct": ter_raw,
        "exact_match_pct": em_canon_pct,
        "exact_match_raw_pct": em_raw_pct,
        "total_ref_tokens": total_ref_tokens,
        "unique_ref_tokens": len(uniq_ref),
        "ref_token_vocab_coverage_pct": round(len(in_vocab_ref) / max(len(all_ref_tokens), 1) * 100.0, 2),
        "ref_type_vocab_coverage_pct": round(len(uniq_covered) / max(len(uniq_ref), 1) * 100.0, 2),
        "oov_token_count": len(all_oov_tokens),
        "oov_token_rate_pct": round(len(all_oov_tokens) / max(len(all_ref_tokens), 1) * 100.0, 2),
        "oov_unique_tokens": oov_unique,
        "oov_sequences_count": seqs_with_oov,
        "oov_sequences_pct": round(seqs_with_oov / max(total_samples, 1) * 100.0, 2),
        "mean_ref_len": round(total_ref_tokens / max(total_samples, 1), 2),
        "mean_pred_len": round(float(np.mean(pred_lengths)) if pred_lengths else 0.0, 2),
        "empty_predictions_count": empty_preds,
        "empty_predictions_pct": round(empty_preds / max(total_samples, 1) * 100.0, 2),
        "unique_pred_tokens_used": len(pred_token_counter),
        "top_1_pred_token_share_pct": top_1_share,
        "top_5_pred_tokens_share_pct": top_5_share,
        "top_10_predicted_tokens": top_10,
        "top_5_full_pred_sequences": pred_seq_counter.most_common(5),
        "confidence_stats": {
            "mean": round(float(confs.mean()), 4),
            "median": round(float(np.median(confs)), 4),
            "p10": round(float(np.percentile(confs, 10)), 4),
            "p90": round(float(np.percentile(confs, 90)), 4),
            "abstained_below_035_pct": round(abstained_count / max(total_samples, 1) * 100.0, 2),
        },
        "frame_emissions": {
            "total_valid_subsampled_frames": total_valid_out_frames,
            "blank_frames": total_blank_frames,
            "blank_frames_pct": round(total_blank_frames / max(total_valid_out_frames, 1) * 100.0, 2),
            "mean_blank_softmax_prob": round(float(np.mean(blank_softmax_probs)) if blank_softmax_probs else 0.0, 4),
            "nonblank_frames": total_nonblank_frames,
            "nonblank_at_t0": nonblank_at_t0,
            "nonblank_at_interior": nonblank_at_interior,
            "nonblank_at_last": nonblank_at_last,
            "interior_share_of_nonblank_pct": round(nonblank_at_interior / max(total_nonblank_frames, 1) * 100.0, 2),
        },
    }
    return {"summary": summary, "predictions": predictions_list}


# ==============================================================================
# Controlled Training Loop (Section 8)
# ==============================================================================
def run_training_and_evaluation() -> Dict:
    print("=" * 75)
    print("SignBridge AI — Phase 12.8 Repaired Masked BiGRU-CTC Training & Eval")
    print("=" * 75)

    hashes_start = verify_protected_checkpoints()
    print("Verified protected checkpoint hashes (start):", hashes_start)

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Disable TF32 so CUDA FP32 matmuls/convs match IEEE-754 batch-invariance tolerances
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = StageACleanGlossVocab.from_dict(json.load(f))
    print(f"Loaded Stage A Clean Vocab: {len(vocab)} tokens (blank=0 + {len(vocab)-1} lexical, zero <UNK>)")

    # Datasets
    ds_train = StageAP128Dataset(MANIFEST_PATH, "train", vocab, require_in_vocab_for_ctc=True)
    ds_train_csltr = StageAP128Dataset(MANIFEST_PATH, "train", vocab, dataset_source="isl_csltr", require_in_vocab_for_ctc=True)
    ds_train_islvt = StageAP128Dataset(MANIFEST_PATH, "train", vocab, dataset_source="islvt", require_in_vocab_for_ctc=True)

    # Primary validation regime: CSLTR signer 6 (0% OOV!)
    ds_val_csltr = StageAP128Dataset(MANIFEST_PATH, "val", vocab, dataset_source="isl_csltr", require_in_vocab_for_ctc=True)
    ds_val_islvt = StageAP128Dataset(MANIFEST_PATH, "val", vocab, dataset_source="islvt", require_in_vocab_for_ctc=False)

    # Held-out test regimes
    ds_test_csltr = StageAP128Dataset(MANIFEST_PATH, "test", vocab, dataset_source="isl_csltr", require_in_vocab_for_ctc=False)
    ds_test_islvt = StageAP128Dataset(MANIFEST_PATH, "test", vocab, dataset_source="islvt", require_in_vocab_for_ctc=False)

    print("Exact sample counts (CTC valid):")
    print(f"  Train total: {len(ds_train)} (CSLTR={len(ds_train_csltr)}, ISLVT={len(ds_train_islvt)})")
    print(f"  Val Regime 1 (CSLTR signer 6, primary): {len(ds_val_csltr)}")
    print(f"  Test Regime 2 (CSLTR signer 7):         {len(ds_test_csltr)}")
    print(f"  Val Regime 3 (ISLVT sentence-disjoint): {len(ds_val_islvt)}")
    print(f"  Test Regime 4 (ISLVT sentence-disjoint):{len(ds_test_islvt)}")

    batch_size = 16
    g_train = torch.Generator().manual_seed(seed)
    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, generator=g_train, collate_fn=collate_stage_a_p12_8)
    loader_train_eval = DataLoader(ds_train, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8)
    loader_train_csltr = DataLoader(ds_train_csltr, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8)
    loader_train_islvt = DataLoader(ds_train_islvt, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8)
    loader_val_csltr = DataLoader(ds_val_csltr, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8)
    loader_test_csltr = DataLoader(ds_test_csltr, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8)
    loader_val_islvt = DataLoader(ds_val_islvt, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8)
    loader_test_islvt = DataLoader(ds_test_islvt, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8)

    model = MaskedBiGRUCTCModel(
        input_dim=300,
        d_model=128,
        conv_kernel_size=5,
        conv_stride=2,
        conv_padding=2,
        conv_dilation=1,
        gru_hidden_size=128,
        gru_num_layers=2,
        dropout=0.2,
        vocab_size=len(vocab),
        blank_id=vocab.blank_id,
        zero_infinity=False,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: MaskedBiGRUCTCModel | Params: {total_params:,}")

    # Mandatory pre-flight CTC finite check across ALL training & eligible val sequences
    model.eval()
    ctc_check = nn.CTCLoss(blank=vocab.blank_id, reduction="none", zero_infinity=False)
    with torch.no_grad():
        for name, ldr in [("train", loader_train_eval), ("val_csltr", loader_val_csltr)]:
            for batch in ldr:
                lp, _ = model(batch["features"].to(device), batch["feature_lengths"].to(device), batch["feature_mask"].to(device))
                eff = model.get_subsampled_lengths(batch["feature_lengths"].to(device))
                losses = ctc_check(lp, batch["gloss_ids"].to(device), eff, batch["gloss_lengths"].to(device))
                if not torch.isfinite(losses).all():
                    raise RuntimeError(f"Pre-flight CTC zero_infinity=False failed on {name}!")
    print("Pre-flight CTC zero_infinity=False finite check PASSED across all train and CSLTR val batches.")

    # Pre-training bs=1 vs bs=16 invariance check on the actual device before training
    first_batch = next(iter(loader_val_csltr))
    with torch.no_grad():
        _, lg_16 = model(
            first_batch["features"].to(device),
            first_batch["feature_lengths"].to(device),
            first_batch["feature_mask"].to(device),
        )
        eff_lens_b = model.get_subsampled_lengths(first_batch["feature_lengths"].to(device))
        max_pre_diff = 0.0
        for b in range(first_batch["features"].size(0)):
            L_b = int(first_batch["feature_lengths"][b].item())
            L_out_b = int(eff_lens_b[b].item())
            f1 = first_batch["features"][b : b + 1, :L_b, :].to(device)
            l1 = first_batch["feature_lengths"][b : b + 1].to(device)
            _, lg_1 = model(f1, l1)
            diff = float((lg_16[b, :L_out_b, :] - lg_1[0, :L_out_b, :]).abs().max().item())
            max_pre_diff = max(max_pre_diff, diff)
    print(f"Pre-training bs=1 vs bs=16 max_abs_logit_diff on {device}: {max_pre_diff:.2e}")
    if max_pre_diff >= 1e-5:
        raise RuntimeError(f"Training blocked: bs=1 vs bs=16 diff {max_pre_diff} >= 1e-5!")

    config = {
        "architecture": "MaskedBiGRUCTCModel (Offline Segmented-Sequence)",
        "feature_version": "V1 (300-D shoulder-normalized)",
        "input_dim": 300,
        "d_model": 128,
        "conv_kernel_size": 5,
        "conv_stride": 2,
        "conv_padding": 2,
        "gru_hidden_size": 128,
        "gru_num_layers": 2,
        "gru_output_dim": 256,
        "dropout": 0.2,
        "vocab_size": len(vocab),
        "blank_id": 0,
        "zero_infinity": False,
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 1e-2,
        "scheduler": "CosineAnnealingLR",
        "max_epochs": 50,
        "grad_clip_max_norm": 1.0,
        "seed": seed,
        "early_stopping_regime": "CSLTR validation (signer_06_volunteer, 0% OOV)",
        "early_stopping_metric": "lowest csltr_val_ter_pct with csltr_val_loss tie-break",
        "train_samples": len(ds_train),
        "val_csltr_samples": len(ds_val_csltr),
        "val_islvt_samples": len(ds_val_islvt),
        "test_csltr_samples": len(ds_test_csltr),
        "test_islvt_samples": len(ds_test_islvt),
    }
    with open(CKPT_DIR / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    max_epochs = 50
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    # Checkpoint selection strictly on primary CSLTR validation regime (never test!).
    best_val_loss = float("inf")
    best_val_ter = float("inf")
    best_ter_tiebreak_loss = float("inf")
    best_epoch = 0
    patience = 18
    no_improve_epochs = 0
    history = []

    print("\n--- Starting Controlled Baseline Training (Max 50 Epochs) ---")
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_items = 0

        for batch in loader_train:
            feats = batch["features"].to(device)
            f_lens = batch["feature_lengths"].to(device)
            mask = batch["feature_mask"].to(device)
            targets = batch["gloss_ids"].to(device)
            t_lens = batch["gloss_lengths"].to(device)

            optimizer.zero_grad()
            log_probs, _ = model(feats, f_lens, mask)
            loss = model.compute_loss(log_probs, targets, f_lens, t_lens)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training CTC loss at epoch {epoch}: {loss.item()}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            B = feats.size(0)
            train_loss_sum += float(loss.item()) * B
            train_items += B

        scheduler.step()
        avg_train_loss = train_loss_sum / max(train_items, 1)

        # Evaluate primary CSLTR val AND track separate ISLVT val loss/TER (never used for early stopping!)
        val_csltr_res = evaluate_regime(model, loader_val_csltr, vocab, device, "val_regime_1_csltr_signer6")
        vc_sum = val_csltr_res["summary"]
        csltr_loss = float(vc_sum["ctc_loss"])
        csltr_ter = float(vc_sum["ter_pct"])
        csltr_em = float(vc_sum["exact_match_pct"])
        interior_pct = float(vc_sum["frame_emissions"]["interior_share_of_nonblank_pct"])

        val_islvt_res = evaluate_regime(model, loader_val_islvt, vocab, device, "val_regime_3_islvt")
        vi_sum = val_islvt_res["summary"]

        history.append({
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "train_loss": round(avg_train_loss, 4),
            "csltr_val_loss": round(csltr_loss, 4),
            "csltr_val_ter_pct": csltr_ter,
            "csltr_val_em_pct": csltr_em,
            "csltr_val_interior_nonblank_pct": interior_pct,
            "csltr_val_mean_pred_len": vc_sum["mean_pred_len"],
            "islvt_val_in_vocab_loss": vi_sum["ctc_loss"],
            "islvt_val_ter_pct": vi_sum["ter_pct"],
        })

        loss_improved = csltr_loss < best_val_loss
        if loss_improved:
            best_val_loss = csltr_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "csltr_val_loss": csltr_loss,
                "csltr_val_ter": csltr_ter,
                "config": config,
            }, CKPT_DIR / "stage_a_best_val_loss.pt")

        ter_improved = (csltr_ter < best_val_ter) or (
            csltr_ter == best_val_ter and csltr_loss < best_ter_tiebreak_loss
        )
        if ter_improved:
            best_val_ter = csltr_ter
            best_ter_tiebreak_loss = csltr_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "csltr_val_loss": csltr_loss,
                "csltr_val_ter": csltr_ter,
                "csltr_val_em": csltr_em,
                "config": config,
                "vocab": vocab.to_dict(),
            }, CKPT_DIR / "stage_a_best.pt")

        if loss_improved or ter_improved:
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        mark = "*" if ter_improved else ("+" if loss_improved else " ")
        print(
            f"Epoch {epoch:02d}/{max_epochs:02d} | TrainLoss={avg_train_loss:.4f} | "
            f"CSLTR ValLoss={csltr_loss:.4f} TER={csltr_ter:5.2f}% EM={csltr_em:4.1f}% "
            f"IntNonBlank={interior_pct:5.1f}% MeanLen={vc_sum['mean_pred_len']:4.2f} {mark}"
        )

        # Wait at least 20 epochs before early stopping so cosine LR has time to converge
        if epoch >= 20 and no_improve_epochs >= patience:
            print(f"Early stopping at epoch {epoch} (no CSLTR val improvement for {patience} epochs).")
            break

    pd.DataFrame(history).to_csv(LOGS_DIR / "p12_8_stage_a_training_history.csv", index=False)
    print(f"\nTraining Finished. Best Checkpoint Epoch {best_epoch}: CSLTR Val TER={best_val_ter:.2f}%")

    # ==============================================================================
    # Final Deterministic Evaluation Using Best Checkpoint
    # ==============================================================================
    best_ckpt = torch.load(CKPT_DIR / "stage_a_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    regimes = [
        ("train_all", loader_train_eval),
        ("train_csltr", loader_train_csltr),
        ("train_islvt", loader_train_islvt),
        ("regime_1_csltr_val_signer6", loader_val_csltr),
        ("regime_2_csltr_test_signer7", loader_test_csltr),
        ("regime_3_islvt_val_sentence_disjoint", loader_val_islvt),
        ("regime_4_islvt_test_sentence_disjoint", loader_test_islvt),
    ]

    summaries = {}
    all_preds = []
    for r_name, ldr in regimes:
        res = evaluate_regime(model, ldr, vocab, device, r_name)
        summaries[r_name] = res["summary"]
        all_preds.extend(res["predictions"])

    # Verify post-training bs=1 vs bs=16 exact logit invariance on ALL Regime 1 CSLTR val samples!
    max_post_diff = 0.0
    decode_mismatches = 0
    for batch in loader_val_csltr:
        feats = batch["features"].to(device)
        lens = batch["feature_lengths"].to(device)
        mask = batch["feature_mask"].to(device)
        _, lg_b = model(feats, lens, mask)
        eff = model.get_subsampled_lengths(lens)
        dec_b = model.decode_greedy(lg_b, lens, vocab)
        for b in range(feats.size(0)):
            L_b = int(lens[b].item())
            Lo_b = int(eff[b].item())
            _, lg_1 = model(feats[b : b + 1, :L_b, :], lens[b : b + 1])
            dec_1 = model.decode_greedy(lg_1, lens[b : b + 1], vocab)[0]
            diff = float((lg_b[b, :Lo_b, :] - lg_1[0, :Lo_b, :]).abs().max().item())
            max_post_diff = max(max_post_diff, diff)
            if dec_b[b]["gloss"] != dec_1["gloss"]:
                decode_mismatches += 1

    print(f"\nPost-training Val bs=1 vs bs=16 invariance: max_abs_diff={max_post_diff:.2e}, decode_mismatches={decode_mismatches}")
    assert max_post_diff < 1e-5 and decode_mismatches == 0

    # Save full predictions & curated qualitative examples
    df_preds = pd.DataFrame(all_preds)
    df_preds.to_csv(LOGS_DIR / "p12_8_stage_a_all_predictions.csv", index=False)

    qual_parts = []
    for r_name in [
        "regime_1_csltr_val_signer6",
        "regime_2_csltr_test_signer7",
        "regime_3_islvt_val_sentence_disjoint",
        "regime_4_islvt_test_sentence_disjoint",
    ]:
        sub = df_preds[df_preds["regime"] == r_name]
        em_sub = sub[sub["exact_match_canonical"] == True].head(3)
        non_em_sub = sub[sub["exact_match_canonical"] == False].head(5)
        qual_parts.extend([em_sub, non_em_sub])
    df_qual = pd.concat(qual_parts).drop_duplicates(subset=["regime", "sample_id"])
    df_qual.to_csv(LOGS_DIR / "p12_8_qualitative_examples.csv", index=False)

    eval_payload = {
        "best_epoch": best_epoch,
        "checkpoint_path": str(CKPT_DIR / "stage_a_best.pt"),
        "post_training_bs1_vs_bs16_invariance": {
            "max_abs_logit_diff": max_post_diff,
            "decode_mismatches": decode_mismatches,
        },
        "regimes": summaries,
    }
    with open(LOGS_DIR / "p12_8_stage_a_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    print("\n=== FOUR-REGIME EVALUATION SUMMARY ===")
    for r_name in [
        "train_all",
        "regime_1_csltr_val_signer6",
        "regime_2_csltr_test_signer7",
        "regime_3_islvt_val_sentence_disjoint",
        "regime_4_islvt_test_sentence_disjoint",
    ]:
        s = summaries[r_name]
        fe = s["frame_emissions"]
        print(
            f"  {r_name:38s}: N={s['sample_count']:3d} | TER={s['ter_pct']:6.2f}% | EM={s['exact_match_pct']:5.2f}% | "
            f"Loss={str(s['ctc_loss']):6s} | OOV={s['oov_token_count']:2d} ({s['oov_token_rate_pct']:5.1f}%) | "
            f"PredLen={s['mean_pred_len']:4.2f} | Empty={s['empty_predictions_count']:2d} | "
            f"IntNonBlank={fe['interior_share_of_nonblank_pct']:5.1f}% ({fe['nonblank_at_interior']}/{fe['nonblank_frames']})"
        )

    hashes_end = verify_protected_checkpoints()
    assert hashes_start == hashes_end
    print("\nProtected checkpoints verified bitwise unchanged after training & evaluation.")
    return eval_payload


if __name__ == "__main__":
    run_training_and_evaluation()
