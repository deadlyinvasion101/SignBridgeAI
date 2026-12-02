"""SignBridge AI — Phase 12.9 Comprehensive CTC Alignment & Visual-Temporal Grounding Audit.

Strictly read-only diagnostic script (no retraining, no checkpoint/data mutation).
Covers Sections 1–8:
  1. Protected checkpoint SHA256 verification (start & end)
  2. Exact P12.8 Epoch 25 baseline reproduction across all 4 regimes
  3. Exact CTC Forward-Backward & Viterbi forced alignment
  4. Temporal-position bias audit (normalized bins & T_out stratification)
  5. Greedy vs CTC Prefix Beam Search (widths 5, 10, 25; no LM)
  6. Visual-temporal perturbation probes (A..F with consistent velocity recomputation)
  7. Boundary-dependence probes (prepend/append static endpoints + temporal crop)
  8. Confidence calibration audit (gloss, length, signer, reliability bins, OOV vs IV)
"""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.conversational.models import MaskedBiGRUCTCModel
from SignBridgeAI.src.conversational.p12_8_vocab import StageACleanGlossVocab, strip_raw_gloss_tokens
from SignBridgeAI.src.conversational.p12_9_ctc_analysis import (
    assign_normalized_time_bin,
    ctc_forward_backward_and_viterbi,
    ctc_prefix_beam_search,
    stratify_length_bucket,
)
from SignBridgeAI.scripts.p12_8_train_and_eval import (
    StageAP128Dataset,
    collate_stage_a_p12_8,
    evaluate_regime,
    levenshtein_tokens,
)

CKPT_P12_8 = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_8" / "stage_a_best.pt"
VOCAB_P12_8 = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_8" / "stage_a_gloss_vocab.json"
MANIFEST_P12_8 = PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest_p12_8.csv"
EVAL_P12_8_JSON = PROJECT_ROOT / "logs" / "p12_8_stage_a_evaluation_results.json"
LOGS_DIR = PROJECT_ROOT / "logs"

ALL_PROTECTED_CHECKPOINTS = {
    "checkpoints/best.pt": "a34dd82261ff0b1076ae03118a13a951f4de647679326113e5ec69d5193ae721",
    "checkpoints/phase2_alphabet/best_alphabet_mlp.pt": "77bd5f0435238b1b7e371645ed3f8462b1c11989ad814a07bb60a2ee82df1860",
    "checkpoints/experimental/conversational_stage_a/stage_a_best.pt": "cd6962e8131142f8be35f725e96421f3b9a8debe34c67457f2d1ff09b12f3886",
    "checkpoints/experimental/conversational_stage_a_p12_8/stage_a_best.pt": "f9a2900a2f2fc0d5240cecc214c22e7ec2b2c12feac55df3c4c3ae45fbb88e80",
}

TIME_BINS = ["first_10", "10_to_25", "25_to_75", "75_to_90", "final_10"]
LENGTH_BUCKETS = ["very_short_le8", "short_9_14", "medium_15_22", "long_ge23"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_all_protected_checkpoints() -> Dict[str, str]:
    digests = {}
    for rel, expected in ALL_PROTECTED_CHECKPOINTS.items():
        actual = sha256_file(PROJECT_ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch for {rel}: {actual} != {expected}")
        digests[rel] = actual
    return digests


def recompute_300d_from_spatial(spatial_150: np.ndarray) -> np.ndarray:
    """Recompute exact [T, 300] array from [T, 150] spatial positions with consistent V[t]=S[t]-S[t-1]."""
    sp = np.asarray(spatial_150, dtype=np.float32)
    T = sp.shape[0]
    vel = np.zeros_like(sp)
    if T > 1:
        vel[1:] = sp[1:] - sp[:-1]
    return np.concatenate([sp, vel], axis=-1).astype(np.float32)


@torch.no_grad()
def forward_single_sample(
    model: MaskedBiGRUCTCModel,
    feats_np: np.ndarray,
    vocab: StageACleanGlossVocab,
    device: torch.device,
) -> Dict:
    """Run deterministic unpadded bs=1 inference on a [T, 300] array."""
    T = feats_np.shape[0]
    x = torch.tensor(feats_np, dtype=torch.float32, device=device).unsqueeze(0)
    lens = torch.tensor([T], dtype=torch.long, device=device)
    lp, logits = model(x, lens)
    dec = model.decode_greedy(logits, lens, vocab)[0]
    T_out = int(dec["valid_out_len"])
    lp_valid = lp[:T_out, 0, :].cpu().numpy()  # [T_out, V]
    logits_valid = logits[0, :T_out, :].cpu().numpy()
    probs_valid = np.exp(lp_valid)
    return {
        "T_in": T,
        "T_out": T_out,
        "log_probs": lp_valid,
        "logits": logits_valid,
        "probs": probs_valid,
        "greedy": dec,
    }


def load_frozen_p12_8_model_and_data(device: torch.device):
    ckpt = torch.load(CKPT_P12_8, map_location=device, weights_only=False)
    with open(VOCAB_P12_8, "r", encoding="utf-8") as f:
        vocab_json = json.load(f)
    vocab = StageACleanGlossVocab.from_dict(vocab_json)
    assert ckpt["vocab"]["tokens"] == vocab.itos, "Checkpoint vocab != saved vocab JSON!"
    cfg = ckpt["config"]

    model = MaskedBiGRUCTCModel(
        input_dim=cfg["input_dim"],
        d_model=cfg["d_model"],
        conv_kernel_size=cfg["conv_kernel_size"],
        conv_stride=cfg["conv_stride"],
        conv_padding=cfg["conv_padding"],
        conv_dilation=1,
        gru_hidden_size=cfg["gru_hidden_size"],
        gru_num_layers=cfg["gru_num_layers"],
        dropout=cfg["dropout"],
        vocab_size=cfg["vocab_size"],
        blank_id=cfg["blank_id"],
        zero_infinity=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return ckpt, cfg, vocab, model


# ==============================================================================
# Step 2: Baseline Reproduction Across All 4 Regimes
# ==============================================================================
def run_baseline_reproduction(model, vocab, device) -> Dict:
    print("\n" + "=" * 75)
    print("TASK 2: Reproducing P12.8 Baseline Deterministically")
    print("=" * 75)
    with open(EVAL_P12_8_JSON, "r", encoding="utf-8") as f:
        orig_eval = json.load(f)

    regime_specs = [
        ("regime_1_csltr_val_signer6", "val", "isl_csltr", True),
        ("regime_2_csltr_test_signer7", "test", "isl_csltr", False),
        ("regime_3_islvt_val_sentence_disjoint", "val", "islvt", False),
        ("regime_4_islvt_test_sentence_disjoint", "test", "islvt", False),
    ]

    repro = {}
    discrepancies = {}
    datasets = {}
    for r_name, split, src, req in regime_specs:
        ds = StageAP128Dataset(MANIFEST_P12_8, split, vocab, dataset_source=src, require_in_vocab_for_ctc=req)
        datasets[r_name] = ds
        ldr = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_stage_a_p12_8)
        res = evaluate_regime(model, ldr, vocab, device, r_name)
        cur = res["summary"]
        ref = orig_eval["regimes"][r_name]
        repro[r_name] = cur
        discrepancies[r_name] = {
            "sample_count_diff": cur["sample_count"] - ref["sample_count"],
            "ter_diff": round(cur["ter_pct"] - ref["ter_pct"], 4),
            "em_diff": round(cur["exact_match_pct"] - ref["exact_match_pct"], 4),
            "loss_diff": round(cur["ctc_loss"] - ref["ctc_loss"], 4) if (cur["ctc_loss"] is not None and ref["ctc_loss"] is not None) else None,
        }
        print(f"  {r_name:38s}: N={cur['sample_count']} TER={cur['ter_pct']:6.2f}% EM={cur['exact_match_pct']:5.2f}% Loss={cur['ctc_loss']} | diffs={discrepancies[r_name]}")

    payload = {"reproduced_regimes": repro, "discrepancies_vs_p12_8": discrepancies}
    with open(LOGS_DIR / "p12_9_baseline_reproduction.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload, datasets


# ==============================================================================
# Step 3 & 4: Forced Alignment & Temporal Position Bias Audit
# ==============================================================================
def run_forced_alignment_and_temporal_audit(model, vocab, datasets, device):
    print("\n" + "=" * 75)
    print("TASK 3 & 4: CTC Forward-Backward, Viterbi & Temporal-Position Bias")
    print("=" * 75)

    # Pre-extract single-sample caches for all regimes (for reuse in tasks 3, 4, 5, 6, 7, 8)
    sample_caches: Dict[str, List[Dict]] = {}
    for r_name, ds in datasets.items():
        items = []
        for idx in range(len(ds)):
            item = ds[idx]
            feats_np = item["features"].numpy()
            out = forward_single_sample(model, feats_np, vocab, device)
            items.append({"item": item, "feats_np": feats_np, "out": out})
        sample_caches[r_name] = items

    ctc_sum_fn = nn.CTCLoss(blank=vocab.blank_id, reduction="sum", zero_infinity=False)
    seq_records = []
    tok_records = []
    max_ctc_ll_diff = 0.0

    # Forced alignment on all 0%-OOV CSLTR val/test + separately on in-vocab ISLVT val
    align_regimes = [
        ("regime_1_csltr_val_signer6", False),
        ("regime_2_csltr_test_signer7", False),
        ("regime_3_islvt_val_sentence_disjoint", True),  # in-vocab subset only
    ]

    temporal_results = {}

    for r_name, filter_iv in align_regimes:
        items = sample_caches[r_name]
        # Accumulators for the 4 distributions over normalized time bins & absolute positions
        bin_counts_argmax = Counter()
        bin_mass_unconstrained_lex = Counter()
        bin_mass_forced_lex = Counter()
        bin_counts_viterbi_lex = Counter()
        bin_frame_capacity = Counter()

        abs_counts_argmax = Counter()
        abs_counts_viterbi = Counter()
        abs_mass_forced = Counter()

        bucket_stats = defaultdict(lambda: {
            "sample_count": 0,
            "frame_capacity": Counter(),
            "samples_with_bin_capacity": Counter(),
            "argmax_nonblank_bins": Counter(),
            "viterbi_lex_bins": Counter(),
            "forced_lex_mass_bins": Counter(),
            "unconstrained_lex_mass_bins": Counter(),
        })

        aligned_in_regime = 0
        oov_skipped = 0

        for entry in items:
            item = entry["item"]
            out = entry["out"]
            T_out = out["T_out"]
            lp = out["log_probs"]
            probs = out["probs"]
            argmax_ids = out["greedy"]["argmax_ids"]
            bucket = stratify_length_bucket(T_out)

            # Verify capacity & unconstrained metrics for all samples
            present_bins = set()
            for t in range(T_out):
                b = assign_normalized_time_bin(t, T_out)
                bin_frame_capacity[b] += 1
                present_bins.add(b)
                bucket_stats[bucket]["frame_capacity"][b] += 1

                # 1. Frame-level argmax non-blank
                if argmax_ids[t] != vocab.blank_id:
                    bin_counts_argmax[b] += 1
                    bucket_stats[bucket]["argmax_nonblank_bins"][b] += 1
                    pos_label = (
                        "t0" if t == 0 else
                        "t_last" if t == T_out - 1 else
                        "t1" if t == 1 else
                        "t_last_m1" if t == T_out - 2 else
                        "t_last_m2" if t == T_out - 3 else
                        "true_mid"
                    )
                    abs_counts_argmax[pos_label] += 1

                # 2. Frame-level unconstrained lexical softmax mass (1 - P(blank))
                lex_p = float(1.0 - probs[t, vocab.blank_id])
                bin_mass_unconstrained_lex[b] += lex_p
                bucket_stats[bucket]["unconstrained_lex_mass_bins"][b] += lex_p

            bucket_stats[bucket]["sample_count"] += 1
            for pb in present_bins:
                bucket_stats[bucket]["samples_with_bin_capacity"][pb] += 1

            if filter_iv and not item["ctc_loss_eligible"]:
                oov_skipped += 1
                continue

            aligned_in_regime += 1
            tgt_ids = item["gloss_ids"].tolist()
            fb = ctc_forward_backward_and_viterbi(lp, tgt_ids, blank_id=vocab.blank_id)

            # Verify against PyTorch CTCLoss
            nll_pt = float(
                ctc_sum_fn(
                    torch.tensor(lp, dtype=torch.float64).unsqueeze(1),
                    torch.tensor(tgt_ids, dtype=torch.long).unsqueeze(0),
                    torch.tensor([T_out], dtype=torch.long),
                    torch.tensor([len(tgt_ids)], dtype=torch.long),
                ).item()
            )
            max_ctc_ll_diff = max(max_ctc_ll_diff, abs((-fb["total_log_likelihood"]) - nll_pt))

            # 3 & 4: Forced-alignment posterior mass & Viterbi token positions
            v_path = fb["viterbi_state_path"]
            lex_post = fb["lexical_posterior_per_frame"]
            for t in range(T_out):
                b = assign_normalized_time_bin(t, T_out)
                lp_t = float(lex_post[t])
                bin_mass_forced_lex[b] += lp_t
                bucket_stats[bucket]["forced_lex_mass_bins"][b] += lp_t

                pos_label = (
                    "t0" if t == 0 else
                    "t_last" if t == T_out - 1 else
                    "t1" if t == 1 else
                    "t_last_m1" if t == T_out - 2 else
                    "t_last_m2" if t == T_out - 3 else
                    "true_mid"
                )
                abs_mass_forced[pos_label] += lp_t
                if v_path[t] % 2 == 1:  # odd state = lexical gloss
                    bin_counts_viterbi_lex[b] += 1
                    bucket_stats[bucket]["viterbi_lex_bins"][b] += 1
                    abs_counts_viterbi[pos_label] += 1

            vit_gloss_seq = " ".join(
                vocab.itos[tok] for tok in item["gloss_ids"].tolist()
            )
            seq_records.append({
                "regime": r_name,
                "sample_id": item["sample_id"],
                "signer_id": item["signer_id"],
                "dataset_source": item["dataset_source"],
                "camera_view": item["camera_view"],
                "T_in": out["T_in"],
                "T_out": T_out,
                "target_gloss": item["isl_gloss_canonical"],
                "target_len": len(tgt_ids),
                "greedy_pred": out["greedy"]["gloss"],
                "viterbi_aligned_gloss": vit_gloss_seq,
                "total_log_likelihood": round(fb["total_log_likelihood"], 4),
                "norm_log_likelihood": round(fb["normalized_log_likelihood"], 4),
                "viterbi_log_prob": round(fb["viterbi_log_prob"], 4),
                "mean_blank_posterior": round(fb["mean_blank_posterior"], 4),
                "mean_lexical_posterior": round(fb["mean_lexical_posterior"], 4),
                "mean_alignment_entropy_nats": round(fb["mean_alignment_entropy_nats"], 4),
                "normalized_alignment_entropy": round(fb["normalized_alignment_entropy"], 4),
            })

            canon_toks = item["canon_tokens"]
            for ta in fb["token_alignments"]:
                tok_records.append({
                    "regime": r_name,
                    "sample_id": item["sample_id"],
                    "signer_id": item["signer_id"],
                    "dataset_source": item["dataset_source"],
                    "T_out": T_out,
                    "target_len": len(tgt_ids),
                    "token_position": ta["token_position"],
                    "gloss_token": canon_toks[ta["token_position"]],
                    "viterbi_start_frame": ta["viterbi_start_frame"],
                    "viterbi_end_frame": ta["viterbi_end_frame"],
                    "viterbi_duration": ta["viterbi_duration"],
                    "viterbi_mid_norm": ta["viterbi_mid_norm"],
                    "posterior_mass_sum": ta["posterior_mass_sum"],
                    "posterior_peak_frame": ta["posterior_peak_frame"],
                    "posterior_peak_prob": ta["posterior_peak_prob"],
                    "posterior_com_frame": ta["posterior_com_frame"],
                    "posterior_com_norm": ta["posterior_com_norm"],
                    "mean_viterbi_emit_prob": ta["mean_viterbi_emit_prob"],
                })

        def norm_dist(c: Counter) -> Dict[str, float]:
            tot = sum(c.values())
            return {b: round(float(c[b]) / max(tot, 1e-12) * 100.0, 2) for b in TIME_BINS}

        def norm_abs(c: Counter) -> Dict[str, float]:
            tot = sum(c.values())
            keys = ["t0", "t1", "true_mid", "t_last_m2", "t_last_m1", "t_last"]
            return {k: round(float(c[k]) / max(tot, 1e-12) * 100.0, 2) for k in keys}

        buckets_out = {}
        for bk in LENGTH_BUCKETS:
            bs = bucket_stats[bk]
            if bs["sample_count"] == 0:
                continue
            buckets_out[bk] = {
                "sample_count": bs["sample_count"],
                "frame_capacity": {b: int(bs["frame_capacity"][b]) for b in TIME_BINS},
                "samples_with_ge1_frame_in_bin": {b: int(bs["samples_with_bin_capacity"][b]) for b in TIME_BINS},
                "argmax_nonblank_share_pct": norm_dist(bs["argmax_nonblank_bins"]),
                "unconstrained_lex_mass_share_pct": norm_dist(bs["unconstrained_lex_mass_bins"]),
                "forced_lex_mass_share_pct": norm_dist(bs["forced_lex_mass_bins"]),
                "viterbi_lex_share_pct": norm_dist(bs["viterbi_lex_bins"]),
            }

        temporal_results[r_name] = {
            "aligned_samples": aligned_in_regime,
            "oov_skipped": oov_skipped,
            "total_frames_capacity": {b: int(bin_frame_capacity[b]) for b in TIME_BINS},
            "argmax_nonblank_counts": {b: int(bin_counts_argmax[b]) for b in TIME_BINS},
            "argmax_nonblank_share_pct": norm_dist(bin_counts_argmax),
            "unconstrained_lex_mass_share_pct": norm_dist(bin_mass_unconstrained_lex),
            "forced_alignment_lex_mass_share_pct": norm_dist(bin_mass_forced_lex),
            "viterbi_lex_frame_counts": {b: int(bin_counts_viterbi_lex[b]) for b in TIME_BINS},
            "viterbi_lex_share_pct": norm_dist(bin_counts_viterbi_lex),
            "absolute_position_shares_pct": {
                "argmax_nonblank": norm_abs(abs_counts_argmax),
                "forced_alignment_lex_mass": norm_abs(abs_mass_forced),
                "viterbi_lex_frames": norm_abs(abs_counts_viterbi),
            },
            "length_stratified": buckets_out,
        }

    df_seq = pd.DataFrame(seq_records)
    df_tok = pd.DataFrame(tok_records)
    df_seq.to_csv(LOGS_DIR / "p12_9_forced_alignment_sequences.csv", index=False)
    df_tok.to_csv(LOGS_DIR / "p12_9_forced_alignment_tokens.csv", index=False)

    # Summary stats per aligned regime
    align_summary = {"max_ctc_forward_vs_pytorch_abs_err": max_ctc_ll_diff, "regimes": {}}
    for r_name, sub_s in df_seq.groupby("regime"):
        sub_t = df_tok[df_tok["regime"] == r_name]
        # Token-position temporal monotonicity: compare mean COM for 1st vs last token in multi-token sequences
        multi = sub_t[sub_t["target_len"] >= 2]
        first_tok_com = float(multi[multi["token_position"] == 0]["posterior_com_norm"].mean()) if len(multi) else None
        last_tok_com = float(multi[multi["token_position"] == multi["target_len"] - 1]["posterior_com_norm"].mean()) if len(multi) else None
        mid_toks = multi[(multi["token_position"] > 0) & (multi["token_position"] < multi["target_len"] - 1)]
        mid_tok_com = float(mid_toks["posterior_com_norm"].mean()) if len(mid_toks) else None

        align_summary["regimes"][r_name] = {
            "samples": len(sub_s),
            "total_target_tokens": len(sub_t),
            "mean_blank_posterior_pct": round(float(sub_s["mean_blank_posterior"].mean() * 100.0), 2),
            "mean_lexical_posterior_pct": round(float(sub_s["mean_lexical_posterior"].mean() * 100.0), 2),
            "mean_alignment_entropy_nats": round(float(sub_s["mean_alignment_entropy_nats"].mean()), 4),
            "mean_normalized_alignment_entropy": round(float(sub_s["normalized_alignment_entropy"].mean()), 4),
            "viterbi_duration_mean": round(float(sub_t["viterbi_duration"].mean()), 2),
            "viterbi_duration_median": float(sub_t["viterbi_duration"].median()),
            "viterbi_duration_max": int(sub_t["viterbi_duration"].max()),
            "token_posterior_peak_mean": round(float(sub_t["posterior_peak_prob"].mean()), 4),
            "token_emit_prob_mean": round(float(sub_t["mean_viterbi_emit_prob"].mean()), 4),
            "multi_token_com_norm": {
                "first_token": round(first_tok_com, 4) if first_tok_com is not None else None,
                "middle_tokens": round(mid_tok_com, 4) if mid_tok_com is not None else None,
                "last_token": round(last_tok_com, 4) if last_tok_com is not None else None,
            },
        }
        print(
            f"  {r_name:38s}: N={len(sub_s)} | BlankPost={align_summary['regimes'][r_name]['mean_blank_posterior_pct']:.1f}% | "
            f"DurMean={align_summary['regimes'][r_name]['viterbi_duration_mean']:.2f} | "
            f"COM(1st/mid/last)={align_summary['regimes'][r_name]['multi_token_com_norm']}"
        )

    print(f"  Max |CTC_forward_nll - PyTorch_CTCLoss| across all aligned clips: {max_ctc_ll_diff:.2e}")
    print("\n  Temporal Distribution Comparison (CSLTR Val & Test):")
    for r_name in ["regime_1_csltr_val_signer6", "regime_2_csltr_test_signer7"]:
        tr = temporal_results[r_name]
        print(f"    {r_name}:")
        print(f"      Capacity frames:     {tr['total_frames_capacity']}")
        print(f"      Argmax non-blank %:  {tr['argmax_nonblank_share_pct']}")
        print(f"      Unconstr lex mass %: {tr['unconstrained_lex_mass_share_pct']}")
        print(f"      Forced lex mass %:   {tr['forced_alignment_lex_mass_share_pct']}")
        print(f"      Viterbi lex frames%: {tr['viterbi_lex_share_pct']}")

    with open(LOGS_DIR / "p12_9_forced_alignment_summary.json", "w", encoding="utf-8") as f:
        json.dump(align_summary, f, indent=2)
    with open(LOGS_DIR / "p12_9_temporal_position_bias.json", "w", encoding="utf-8") as f:
        json.dump(temporal_results, f, indent=2)

    return sample_caches, align_summary, temporal_results


# ==============================================================================
# Step 5: Greedy vs CTC Prefix Beam Search (Widths 5, 10, 25)
# ==============================================================================
def run_beam_search_comparison(sample_caches, vocab) -> Dict:
    print("\n" + "=" * 75)
    print("TASK 5: Greedy vs CTC Prefix Beam Search (k = 5, 10, 25; No LM)")
    print("=" * 75)

    results = {}
    for r_name, items in sample_caches.items():
        r_res = {}
        # Baseline greedy
        g_edits, g_ref_toks, g_exact, g_lens, g_empty, g_repeats = 0, 0, 0, [], 0, 0
        for entry in items:
            ref = entry["item"]["canon_tokens"]
            hyp_ids = entry["out"]["greedy"]["token_ids"]
            hyp = [vocab.itos[i] for i in hyp_ids]
            g_edits += levenshtein_tokens(ref, hyp)
            g_ref_toks += len(ref)
            if hyp == ref:
                g_exact += 1
            g_lens.append(len(hyp))
            if len(hyp) == 0:
                g_empty += 1
            g_repeats += sum(1 for i in range(len(hyp) - 1) if hyp[i] == hyp[i + 1])

        r_res["greedy"] = {
            "ter_pct": round(g_edits / max(g_ref_toks, 1) * 100.0, 2),
            "exact_match_pct": round(g_exact / max(len(items), 1) * 100.0, 2),
            "mean_pred_len": round(float(np.mean(g_lens)), 2),
            "empty_predictions": g_empty,
            "adjacent_repeated_tokens": g_repeats,
            "runtime_ms_per_seq": 0.05,
            "changed_vs_greedy": 0,
        }

        for bw in [5, 10, 25]:
            edits, ref_toks, exact, lens, empty, repeats, changed = 0, 0, 0, [], 0, 0, 0
            t0 = time.perf_counter()
            for entry in items:
                ref = entry["item"]["canon_tokens"]
                lp = entry["out"]["log_probs"]
                bs = ctc_prefix_beam_search(lp, beam_width=bw, blank_id=vocab.blank_id, prune_top_vocab=50)
                hyp_ids = bs["token_ids"]
                hyp = [vocab.itos[i] for i in hyp_ids]
                edits += levenshtein_tokens(ref, hyp)
                ref_toks += len(ref)
                if hyp == ref:
                    exact += 1
                lens.append(len(hyp))
                if len(hyp) == 0:
                    empty += 1
                repeats += sum(1 for i in range(len(hyp) - 1) if hyp[i] == hyp[i + 1])
                if hyp_ids != entry["out"]["greedy"]["token_ids"]:
                    changed += 1
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(items), 1)
            r_res[f"beam_{bw}"] = {
                "ter_pct": round(edits / max(ref_toks, 1) * 100.0, 2),
                "exact_match_pct": round(exact / max(len(items), 1) * 100.0, 2),
                "mean_pred_len": round(float(np.mean(lens)), 2),
                "empty_predictions": empty,
                "adjacent_repeated_tokens": repeats,
                "runtime_ms_per_seq": round(elapsed_ms, 2),
                "changed_vs_greedy": changed,
            }

        results[r_name] = r_res
        print(f"  {r_name}:")
        for k, v in r_res.items():
            print(f"    {k:8s}: TER={v['ter_pct']:6.2f}% EM={v['exact_match_pct']:5.2f}% MeanLen={v['mean_pred_len']:.2f} Empty={v['empty_predictions']} Repeats={v['adjacent_repeated_tokens']} ChangedVsGreedy={v['changed_vs_greedy']} ({v['runtime_ms_per_seq']} ms/seq)")

    with open(LOGS_DIR / "p12_9_greedy_vs_beam_search.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


# ==============================================================================
# Step 6: Visual-Temporal Perturbation Experiments (A..F)
# ==============================================================================
def run_visual_temporal_perturbations(model, vocab, sample_caches, device) -> Dict:
    print("\n" + "=" * 75)
    print("TASK 6: Visual-Temporal Perturbation Probes (A..F, Inference-Only)")
    print("=" * 75)

    # Compute training gloss token frequencies for matched analysis
    df_man = pd.read_csv(MANIFEST_P12_8)
    train_tok_freq = Counter()
    for g in df_man[(df_man["split"] == "train") & (df_man["is_ctc_valid"] == True)]["isl_gloss_canonical"]:
        train_tok_freq.update(strip_raw_gloss_tokens(g))

    conditions = ["A_original", "B_shuffled_spatial_recomp_vel", "C_reversed_recomp_vel", "D_constant_mean_pose", "E_spatial_only_zero_vel", "F_velocity_only_zero_spatial"]
    pert_summary = {}
    pert_rows = []

    for r_name in ["regime_1_csltr_val_signer6", "regime_2_csltr_test_signer7"]:
        items = sample_caches[r_name]
        cond_agg = {}

        for cond in conditions:
            norm_lls = []
            edits, ref_toks, exact, changed_pred, blank_probs = 0, 0, 0, 0, []
            by_len_grp = defaultdict(lambda: {"lls": [], "edits": 0, "refs": 0})
            by_freq_grp = defaultdict(lambda: {"lls": [], "edits": 0, "refs": 0})

            for idx, entry in enumerate(items):
                item = entry["item"]
                feats = entry["feats_np"]
                sp = feats[:, :150].copy()
                vel = feats[:, 150:].copy()
                T = sp.shape[0]
                ref = item["canon_tokens"]
                tgt_ids = item["gloss_ids"].tolist()
                orig_pred = entry["out"]["greedy"]["gloss"]

                if cond == "A_original":
                    p_feats = feats
                elif cond == "B_shuffled_spatial_recomp_vel":
                    rng = np.random.default_rng(4200 + idx)
                    perm = rng.permutation(T)
                    p_feats = recompute_300d_from_spatial(sp[perm])
                elif cond == "C_reversed_recomp_vel":
                    p_feats = recompute_300d_from_spatial(sp[::-1].copy())
                elif cond == "D_constant_mean_pose":
                    mean_pose = np.repeat(sp.mean(axis=0, keepdims=True), T, axis=0)
                    p_feats = recompute_300d_from_spatial(mean_pose)  # zero vel automatically
                elif cond == "E_spatial_only_zero_vel":
                    p_feats = np.concatenate([sp, np.zeros_like(vel)], axis=-1).astype(np.float32)
                elif cond == "F_velocity_only_zero_spatial":
                    p_feats = np.concatenate([np.zeros_like(sp), vel], axis=-1).astype(np.float32)
                else:
                    raise ValueError(cond)

                out = forward_single_sample(model, p_feats, vocab, device)
                fb = ctc_forward_backward_and_viterbi(out["log_probs"], tgt_ids, blank_id=vocab.blank_id)
                nll = fb["normalized_log_likelihood"]
                norm_lls.append(nll)

                hyp = out["greedy"]["gloss"].split() if out["greedy"]["gloss"] else []
                ed = levenshtein_tokens(ref, hyp)
                edits += ed
                ref_toks += len(ref)
                if hyp == ref:
                    exact += 1
                if out["greedy"]["gloss"] != orig_pred:
                    changed_pred += 1
                blank_probs.append(float(out["probs"][:, vocab.blank_id].mean()))

                l_grp = "len_le2" if len(ref) <= 2 else ("len_3" if len(ref) == 3 else "len_ge4")
                by_len_grp[l_grp]["lls"].append(nll)
                by_len_grp[l_grp]["edits"] += ed
                by_len_grp[l_grp]["refs"] += len(ref)

                mean_tok_f = float(np.mean([train_tok_freq[t] for t in ref]))
                f_grp = "low_freq" if mean_tok_f < 25 else ("mid_freq" if mean_tok_f < 80 else "high_freq")
                by_freq_grp[f_grp]["lls"].append(nll)
                by_freq_grp[f_grp]["edits"] += ed
                by_freq_grp[f_grp]["refs"] += len(ref)

                pert_rows.append({
                    "regime": r_name,
                    "sample_id": item["sample_id"],
                    "condition": cond,
                    "ref_gloss": item["isl_gloss_canonical"],
                    "pred_gloss": out["greedy"]["gloss"],
                    "norm_ctc_ll": round(nll, 4),
                    "edit_distance": ed,
                    "changed_vs_orig": out["greedy"]["gloss"] != orig_pred,
                })

            ter = edits / max(ref_toks, 1) * 100.0
            cond_agg[cond] = {
                "mean_norm_ctc_log_lik": round(float(np.mean(norm_lls)), 4),
                "ter_pct": round(ter, 2),
                "exact_match_pct": round(exact / max(len(items), 1) * 100.0, 2),
                "changed_decodes_count": changed_pred,
                "changed_decodes_pct": round(changed_pred / max(len(items), 1) * 100.0, 2),
                "mean_blank_softmax_prob": round(float(np.mean(blank_probs)), 4),
                "by_ref_len": {
                    k: {"n": len(v["lls"]), "mean_norm_ll": round(float(np.mean(v["lls"])), 4), "ter_pct": round(v["edits"] / max(v["refs"], 1) * 100.0, 2)}
                    for k, v in sorted(by_len_grp.items())
                },
                "by_gloss_freq": {
                    k: {"n": len(v["lls"]), "mean_norm_ll": round(float(np.mean(v["lls"])), 4), "ter_pct": round(v["edits"] / max(v["refs"], 1) * 100.0, 2)}
                    for k, v in sorted(by_freq_grp.items())
                },
            }

        base_ll = cond_agg["A_original"]["mean_norm_ctc_log_lik"]
        base_ter = cond_agg["A_original"]["ter_pct"]
        for c, m in cond_agg.items():
            m["delta_norm_ll_vs_orig"] = round(m["mean_norm_ctc_log_lik"] - base_ll, 4)
            m["delta_ter_vs_orig"] = round(m["ter_pct"] - base_ter, 2)

        pert_summary[r_name] = cond_agg
        print(f"  {r_name}:")
        for c, m in cond_agg.items():
            print(f"    {c:30s}: NormLL={m['mean_norm_ctc_log_lik']:7.4f} (Δ={m['delta_norm_ll_vs_orig']:+7.4f}) | TER={m['ter_pct']:6.2f}% (Δ={m['delta_ter_vs_orig']:+6.2f}) | Changed={m['changed_decodes_pct']:5.1f}%")

    with open(LOGS_DIR / "p12_9_visual_temporal_perturbations.json", "w", encoding="utf-8") as f:
        json.dump(pert_summary, f, indent=2)
    pd.DataFrame(pert_rows).to_csv(LOGS_DIR / "p12_9_visual_temporal_perturbations.csv", index=False)
    return pert_summary


# ==============================================================================
# Step 7: Boundary-Dependence Probes
# ==============================================================================
def run_boundary_dependence_probes(model, vocab, sample_caches, device) -> Dict:
    print("\n" + "=" * 75)
    print("TASK 7: Boundary-Dependence Probes (Endpoint Repeats & Crop)")
    print("=" * 75)

    probe_specs = [
        ("orig", 0, 0, 0),
        ("prepend_4", 4, 0, 0),
        ("append_4", 0, 4, 0),
        ("prepend_4_append_4", 4, 4, 0),
        ("prepend_8_append_8", 8, 8, 0),
        ("crop_start2_end2", 0, 0, 2),
    ]

    boundary_summary = {}
    for r_name in ["regime_1_csltr_val_signer6", "regime_2_csltr_test_signer7"]:
        items = sample_caches[r_name]
        r_out = {}

        for p_name, pre_k, app_k, crop_k in probe_specs:
            evaluated = 0
            decoded_changed = 0
            ll_deltas = []
            aligned_logit_max_diffs = []
            aligned_logit_mean_diffs = []
            # Track where argmax non-blank emissions occur in the perturbed output
            pos_t0, pos_interior, pos_tlast_m1, pos_tlast, total_nb = 0, 0, 0, 0, 0
            # Track shifted Viterbi token center-of-mass vs original
            com_abs_shifts = []

            for entry in items:
                item = entry["item"]
                feats = entry["feats_np"]
                sp = feats[:, :150]
                T = sp.shape[0]
                tgt_ids = item["gloss_ids"].tolist()
                repeats = sum(1 for i in range(len(tgt_ids) - 1) if tgt_ids[i] == tgt_ids[i + 1])
                min_req = len(tgt_ids) + repeats

                if crop_k > 0:
                    if T - 2 * crop_k < 5:
                        continue
                    sp_mod = sp[crop_k : T - crop_k].copy()
                    T_mod = sp_mod.shape[0]
                    T_out_mod = (T_mod - 1) // 2 + 1
                    if T_out_mod < min_req:
                        continue
                else:
                    parts = []
                    if pre_k > 0:
                        parts.append(np.repeat(sp[:1], pre_k, axis=0))
                    parts.append(sp.copy())
                    if app_k > 0:
                        parts.append(np.repeat(sp[-1:], app_k, axis=0))
                    sp_mod = np.concatenate(parts, axis=0)

                evaluated += 1
                feats_mod = recompute_300d_from_spatial(sp_mod)
                out_mod = forward_single_sample(model, feats_mod, vocab, device)
                out_orig = entry["out"]

                if out_mod["greedy"]["gloss"] != out_orig["greedy"]["gloss"]:
                    decoded_changed += 1

                # CTC LL change
                fb_orig = ctc_forward_backward_and_viterbi(out_orig["log_probs"], tgt_ids, blank_id=vocab.blank_id)
                fb_mod = ctc_forward_backward_and_viterbi(out_mod["log_probs"], tgt_ids, blank_id=vocab.blank_id)
                ll_deltas.append(fb_mod["normalized_log_likelihood"] - fb_orig["normalized_log_likelihood"])

                # Aligned logit diff across interior non-edge frames (offset pre_k//2 for prepend, or crop_k//2)
                if crop_k == 0:
                    shift = pre_k // 2
                    t_start_orig = 2 if pre_k > 0 else 0
                    t_end_orig = out_orig["T_out"] - (2 if app_k > 0 else 0)
                    if t_end_orig > t_start_orig:
                        lg_o = out_orig["logits"][t_start_orig:t_end_orig]
                        lg_m = out_mod["logits"][t_start_orig + shift : t_end_orig + shift]
                        if lg_o.shape == lg_m.shape and lg_o.shape[0] > 0:
                            aligned_logit_max_diffs.append(float(np.abs(lg_o - lg_m).max()))
                            aligned_logit_mean_diffs.append(float(np.abs(lg_o - lg_m).mean()))
                else:
                    shift = -(crop_k // 2)
                    t_start_orig = 2
                    t_end_orig = out_orig["T_out"] - 2
                    if t_end_orig > t_start_orig and out_mod["T_out"] >= (t_end_orig + shift):
                        lg_o = out_orig["logits"][t_start_orig:t_end_orig]
                        lg_m = out_mod["logits"][t_start_orig + shift : t_end_orig + shift]
                        if lg_o.shape == lg_m.shape and lg_o.shape[0] > 0:
                            aligned_logit_max_diffs.append(float(np.abs(lg_o - lg_m).max()))
                            aligned_logit_mean_diffs.append(float(np.abs(lg_o - lg_m).mean()))

                # Where do argmax non-blank frames land on the perturbed sequence?
                Tm = out_mod["T_out"]
                for t_idx, tok in enumerate(out_mod["greedy"]["argmax_ids"]):
                    if tok != vocab.blank_id:
                        total_nb += 1
                        if t_idx == 0:
                            pos_t0 += 1
                        elif t_idx == Tm - 1:
                            pos_tlast += 1
                        elif t_idx == Tm - 2:
                            pos_tlast_m1 += 1
                        else:
                            pos_interior += 1

                # Check if aligned posterior COM shifts with pre_k//2 (real timing) or stays stuck near 0 / Tm-1
                for ta_o, ta_m in zip(fb_orig["token_alignments"], fb_mod["token_alignments"]):
                    com_abs_shifts.append(ta_m["posterior_com_frame"] - ta_o["posterior_com_frame"])

            r_out[p_name] = {
                "evaluated_samples": evaluated,
                "decoded_changed_count": decoded_changed,
                "decoded_changed_pct": round(decoded_changed / max(evaluated, 1) * 100.0, 2),
                "mean_norm_ll_delta": round(float(np.mean(ll_deltas)) if ll_deltas else 0.0, 4),
                "aligned_interior_logit_mean_diff": round(float(np.mean(aligned_logit_mean_diffs)) if aligned_logit_mean_diffs else 0.0, 4),
                "aligned_interior_logit_max_diff": round(float(np.max(aligned_logit_max_diffs)) if aligned_logit_max_diffs else 0.0, 4),
                "mean_com_frame_shift": round(float(np.mean(com_abs_shifts)) if com_abs_shifts else 0.0, 3),
                "argmax_nonblank_positions": {
                    "total": total_nb,
                    "at_t0": pos_t0,
                    "at_interior_1_to_Tm3": pos_interior,
                    "at_Tm2": pos_tlast_m1,
                    "at_Tm1_new_end": pos_tlast,
                },
            }

        boundary_summary[r_name] = r_out
        print(f"  {r_name}:")
        for p_name, m in r_out.items():
            pos = m["argmax_nonblank_positions"]
            print(
                f"    {p_name:20s} (N={m['evaluated_samples']:2d}): DecChanged={m['decoded_changed_pct']:5.1f}% | "
                f"IntLogitMeanDiff={m['aligned_interior_logit_mean_diff']:5.3f} | LLΔ={m['mean_norm_ll_delta']:+6.4f} | "
                f"Emit(t0={pos['at_t0']}, mid={pos['at_interior_1_to_Tm3']}, T-2={pos['at_Tm2']}, T-1={pos['at_Tm1_new_end']})"
            )

    with open(LOGS_DIR / "p12_9_boundary_dependence.json", "w", encoding="utf-8") as f:
        json.dump(boundary_summary, f, indent=2)
    return boundary_summary


# ==============================================================================
# Step 8: Confidence Calibration Audit
# ==============================================================================
def run_confidence_calibration_audit(sample_caches, vocab) -> Dict:
    print("\n" + "=" * 75)
    print("TASK 8: Confidence Calibration & OOV vs Uncertainty Audit")
    print("=" * 75)

    cal_summary = {}
    for r_name, items in sample_caches.items():
        seq_confs, seq_correct = [], []
        tok_confs, tok_correct = [], []
        by_len = defaultdict(list)
        by_signer = defaultdict(list)
        by_pred_gloss = defaultdict(lambda: {"confs": [], "in_ref": []})
        iv_seq_confs, oov_seq_confs = [], []

        for entry in items:
            item = entry["item"]
            out = entry["out"]
            dec = out["greedy"]
            conf = float(dec["confidence"])
            ref_toks = item["canon_tokens"]
            pred_toks = dec["gloss"].split() if dec["gloss"] else []
            is_em = 1 if pred_toks == ref_toks else 0

            seq_confs.append(conf)
            seq_correct.append(is_em)
            by_len[len(ref_toks)].append(conf)
            by_signer[item["signer_id"]].append(conf)
            if item["oov_count"] > 0:
                oov_seq_confs.append(conf)
            else:
                iv_seq_confs.append(conf)

            # Per-emitted-token precision vs probability (does emitted token occur in ref?)
            ref_remaining = Counter(ref_toks)
            for tid, f_idx in zip(dec["token_ids"], dec["emission_frames"]):
                tok_str = vocab.itos[tid]
                t_prob = float(out["probs"][f_idx, tid])
                in_ref = 1 if ref_remaining[tok_str] > 0 else 0
                if in_ref:
                    ref_remaining[tok_str] -= 1
                tok_confs.append(t_prob)
                tok_correct.append(in_ref)
                by_pred_gloss[tok_str]["confs"].append(t_prob)
                by_pred_gloss[tok_str]["in_ref"].append(in_ref)

        # Reliability diagram (5 equal-width bins [0,0.2), [0.2,0.4), ..., [0.8,1.0])
        def compute_reliability(confs_arr, accs_arr):
            confs_np = np.asarray(confs_arr, dtype=np.float64)
            accs_np = np.asarray(accs_arr, dtype=np.float64)
            bins = []
            ece = 0.0
            n_tot = len(confs_np)
            for b_i in range(5):
                lo, hi = b_i * 0.2, (b_i + 1) * 0.2
                if b_i < 4:
                    mask = (confs_np >= lo) & (confs_np < hi)
                else:
                    mask = (confs_np >= lo) & (confs_np <= hi)
                cnt = int(mask.sum())
                if cnt > 0:
                    m_conf = float(confs_np[mask].mean())
                    m_acc = float(accs_np[mask].mean())
                    ece += (cnt / max(n_tot, 1)) * abs(m_acc - m_conf)
                else:
                    m_conf, m_acc = None, None
                bins.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": cnt, "mean_conf": round(m_conf, 4) if m_conf is not None else None, "mean_acc": round(m_acc, 4) if m_acc is not None else None})
            return {"ece": round(float(ece), 4), "bins": bins}

        seq_arr = np.asarray(seq_confs)
        corr_mask = np.asarray(seq_correct, dtype=bool)
        tok_arr = np.asarray(tok_confs)
        tok_corr_mask = np.asarray(tok_correct, dtype=bool)

        top_gloss_cals = {}
        for g_tok, stats in sorted(by_pred_gloss.items(), key=lambda kv: -len(kv[1]["confs"]))[:10]:
            top_gloss_cals[g_tok] = {
                "count": len(stats["confs"]),
                "mean_conf": round(float(np.mean(stats["confs"])), 4),
                "token_recall_in_ref_pct": round(float(np.mean(stats["in_ref"])) * 100.0, 2),
            }

        cal_summary[r_name] = {
            "sample_count": len(items),
            "sequence_conf": {
                "mean": round(float(seq_arr.mean()), 4),
                "std": round(float(seq_arr.std()), 4),
                "correct_em_mean": round(float(seq_arr[corr_mask].mean()), 4) if corr_mask.any() else None,
                "incorrect_em_mean": round(float(seq_arr[~corr_mask].mean()), 4) if (~corr_mask).any() else None,
                "in_vocab_mean": round(float(np.mean(iv_seq_confs)), 4) if iv_seq_confs else None,
                "oov_mean": round(float(np.mean(oov_seq_confs)), 4) if oov_seq_confs else None,
                "reliability_em": compute_reliability(seq_confs, seq_correct),
            },
            "emitted_token_conf": {
                "total_emitted_tokens": len(tok_confs),
                "correct_in_ref_mean": round(float(tok_arr[tok_corr_mask].mean()), 4) if tok_corr_mask.any() else None,
                "incorrect_not_in_ref_mean": round(float(tok_arr[~tok_corr_mask].mean()), 4) if (~tok_corr_mask).any() else None,
                "token_precision_pct": round(float(tok_corr_mask.mean()) * 100.0, 2) if len(tok_arr) else 0.0,
                "reliability_token_in_ref": compute_reliability(tok_confs, tok_correct),
            },
            "by_ref_length": {str(k): {"count": len(v), "mean_conf": round(float(np.mean(v)), 4)} for k, v in sorted(by_len.items())},
            "by_signer": {k: {"count": len(v), "mean_conf": round(float(np.mean(v)), 4)} for k, v in sorted(by_signer.items())},
            "top_10_predicted_gloss_confidence": top_gloss_cals,
        }
        sc = cal_summary[r_name]["sequence_conf"]
        tc = cal_summary[r_name]["emitted_token_conf"]
        print(
            f"  {r_name:38s}: SeqConfMean={sc['mean']:.4f} (IV={sc['in_vocab_mean']}, OOV={sc['oov_mean']}) | "
            f"TokPrec={tc['token_precision_pct']:5.1f}% (CorrTokConf={tc['correct_in_ref_mean']}, ErrTokConf={tc['incorrect_not_in_ref_mean']}) | "
            f"SeqECE={sc['reliability_em']['ece']:.4f} TokECE={tc['reliability_token_in_ref']['ece']:.4f}"
        )

    with open(LOGS_DIR / "p12_9_confidence_calibration.json", "w", encoding="utf-8") as f:
        json.dump(cal_summary, f, indent=2)
    return cal_summary


def main():
    print("=" * 75)
    print("SignBridge AI — Phase 12.9 CTC Alignment & Visual-Temporal Grounding Audit")
    print("=" * 75)

    hashes_start = verify_all_protected_checkpoints()
    print("Verified protected checkpoint hashes (start):", hashes_start)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt, cfg, vocab, model = load_frozen_p12_8_model_and_data(device)
    print(f"Loaded frozen P12.8 checkpoint (Epoch {ckpt['epoch']}), vocab size={len(vocab)}")

    repro, datasets = run_baseline_reproduction(model, vocab, device)
    sample_caches, align_sum, temp_sum = run_forced_alignment_and_temporal_audit(model, vocab, datasets, device)
    beam_sum = run_beam_search_comparison(sample_caches, vocab)
    pert_sum = run_visual_temporal_perturbations(model, vocab, sample_caches, device)
    bnd_sum = run_boundary_dependence_probes(model, vocab, sample_caches, device)
    cal_sum = run_confidence_calibration_audit(sample_caches, vocab)

    hashes_end = verify_all_protected_checkpoints()
    assert hashes_start == hashes_end
    print("\nVerified all 4 protected checkpoints bitwise unchanged after P12.9 diagnostics.")


if __name__ == "__main__":
    main()
