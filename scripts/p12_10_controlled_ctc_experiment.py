"""SignBridge AI — Phase 12.10 Controlled V2 CTC Transfer & Multi-Seed Grounding Suite.

Runs strict causal experiment comparing:
  - Control:   MaskedBiGRUCTCModel (random init) on V2 hybrid 300-D features
  - Treatment: MaskedBiGRUCTCModel (pretrained isolated backbone) on V2 hybrid 300-D features
holding architecture, 275-token vocab, 810-array manifest, splits, batch size,
loss, augmentation (none), seed (42), and CSLTR Val early stopping identical.

Evaluates:
  - All 4 regimes (full ref + in-vocab subsets, TER, EM, token P/R, OOV, confidence)
  - Per-signer performance breakdown
  - Phase 12.9 grounding suite across BOTH Control & Treatment with 5 shuffle seeds
    and paired per-sample comparisons + 95% confidence intervals
  - GPU peak VRAM, wall-clock training/eval time, and protected checkpoint SHA256s.
"""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from p12_8_train_and_eval import (
    StageAP128Dataset,
    collate_stage_a_p12_8,
    evaluate_regime as base_evaluate_regime,
    levenshtein_tokens,
)
from SignBridgeAI.src.conversational.models import MaskedBiGRUCTCModel
from SignBridgeAI.src.conversational.p12_8_vocab import StageACleanGlossVocab
from SignBridgeAI.src.conversational.p12_9_ctc_analysis import (
    assign_normalized_time_bin,
    ctc_forward_backward_and_viterbi,
)
TIME_BINS = ["first_10", "10_to_25", "25_to_75", "75_to_90", "final_10"]
from SignBridgeAI.src.conversational.p12_10_pretraining import transfer_backbone_to_ctc_model

MANIFEST_PATH = PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest_p12_8.csv"
VOCAB_PATH = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_8" / "stage_a_gloss_vocab.json"
P12_10_DIR = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_10"
ISOLATED_CKPT_PATH = P12_10_DIR / "isolated_pretrained_best.pt"
LOGS_DIR = PROJECT_ROOT / "logs"

SHUFFLE_SEEDS = [101, 202, 303, 404, 505]

PROTECTED_CHECKPOINTS = {
    "checkpoints/best.pt": "a34dd82261ff0b1076ae03118a13a951f4de647679326113e5ec69d5193ae721",
    "checkpoints/phase2_alphabet/best_alphabet_mlp.pt": "77bd5f0435238b1b7e371645ed3f8462b1c11989ad814a07bb60a2ee82df1860",
    "checkpoints/experimental/conversational_stage_a/stage_a_best.pt": "cd6962e8131142f8be35f725e96421f3b9a8debe34c67457f2d1ff09b12f3886",
    "checkpoints/experimental/conversational_stage_a_p12_8/stage_a_best.pt": "f9a2900a2f2fc0d5240cecc214c22e7ec2b2c12feac55df3c4c3ae45fbb88e80",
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


def set_deterministic(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def recompute_velocity_np(spatial: np.ndarray) -> np.ndarray:
    vel = np.zeros_like(spatial, dtype=np.float32)
    if spatial.shape[0] > 1:
        vel[1:] = spatial[1:] - spatial[:-1]
    return np.concatenate([spatial.astype(np.float32), vel], axis=-1)


def token_bag_precision_recall(predictions: List[Dict]) -> Dict[str, float]:
    """Compute token-level precision, recall, and F1 over predicted vs canonical refs."""
    tp = 0
    pred_tot = 0
    ref_tot = 0
    for p in predictions:
        ref_t = p["ref_gloss_canonical"].split() if p["ref_gloss_canonical"] else []
        hyp_t = p["pred_gloss"].split() if p["pred_gloss"] else []
        c_ref = Counter(ref_t)
        c_hyp = Counter(hyp_t)
        tp += sum(min(c_ref[k], c_hyp[k]) for k in c_hyp)
        pred_tot += len(hyp_t)
        ref_tot += len(ref_t)
    prec = tp / pred_tot * 100.0 if pred_tot > 0 else 0.0
    rec = tp / ref_tot * 100.0 if ref_tot > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "token_tp": int(tp),
        "token_precision_pct": round(prec, 2),
        "token_recall_pct": round(rec, 2),
        "token_f1_pct": round(f1, 2),
    }


def evaluate_in_vocab_subset(predictions: List[Dict]) -> Dict:
    iv = [p for p in predictions if int(p["oov_count"]) == 0]
    if not iv:
        return {"sample_count": 0, "ter_pct": None, "exact_match_pct": None, "token_precision_pct": None, "token_recall_pct": None}
    ed = sum(int(p["edit_distance_canonical"]) for p in iv)
    ref_len = sum(int(p["ref_len"]) for p in iv)
    em = sum(1 for p in iv if bool(p["exact_match_canonical"]))
    pr = token_bag_precision_recall(iv)
    return {
        "sample_count": len(iv),
        "ter_pct": round(ed / max(ref_len, 1) * 100.0, 2),
        "exact_match_pct": round(em / len(iv) * 100.0, 2),
        **pr,
    }


def compute_per_signer_breakdown(predictions: List[Dict]) -> Dict[str, Dict]:
    by_signer = defaultdict(list)
    for p in predictions:
        by_signer[f"{p['regime']}::{p['signer_id']}"].append(p)
    out = {}
    for k, rows in sorted(by_signer.items()):
        ed = sum(int(r["edit_distance_canonical"]) for r in rows)
        ref_len = sum(int(r["ref_len"]) for r in rows)
        em = sum(1 for r in rows if bool(r["exact_match_canonical"]))
        pr = token_bag_precision_recall(rows)
        out[k] = {
            "sample_count": len(rows),
            "ter_pct": round(ed / max(ref_len, 1) * 100.0, 2),
            "exact_match_pct": round(em / len(rows) * 100.0, 2),
            "mean_conf": round(float(np.mean([float(r["confidence"]) for r in rows])), 4),
            "oov_sequences": int(sum(1 for r in rows if int(r["oov_count"]) > 0)),
            **pr,
        }
    return out


def mean_and_ci95(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"mean": None, "std": None, "ci95_low": None, "ci95_high": None, "n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    se = s / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    half = 1.96 * se
    return {
        "n": int(len(arr)),
        "mean": round(m, 4),
        "std": round(s, 4),
        "ci95_low": round(m - half, 4),
        "ci95_high": round(m + half, 4),
    }


def train_stage_a_run(
    arm_name: str,
    vocab: StageACleanGlossVocab,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    pretrained_ckpt_path: Optional[Path] = None,
) -> Dict:
    set_deterministic(42)
    arm_dir = P12_10_DIR / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)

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

    transfer_audit = None
    if pretrained_ckpt_path is not None:
        iso_ckpt = torch.load(pretrained_ckpt_path, map_location="cpu", weights_only=False)
        transfer_audit = transfer_backbone_to_ctc_model(iso_ckpt["model_state_dict"], model)
        transfer_audit["source_checkpoint"] = str(pretrained_ckpt_path.relative_to(PROJECT_ROOT))
        transfer_audit["source_best_epoch"] = int(iso_ckpt["epoch"])
        (P12_10_DIR / "transfer_verification_audit.json").write_text(
            json.dumps(transfer_audit, indent=2), encoding="utf-8"
        )
        print(
            f"[{arm_name}] Verified backbone transfer: {transfer_audit['transferred_count']} tensors "
            f"({transfer_audit['transferred_param_tensors_total']:,} params), max_diff={transfer_audit['max_transfer_diff']:.1e}; "
            f"fresh CTC head: {transfer_audit['fresh_initialized_keys']} ({transfer_audit['fresh_head_param_tensors_total']:,} params)"
        )
        # Differential LR: lower LR (3e-4) for pretrained backbone, full 1e-3 for fresh CTC head
        backbone_params = [p for n, p in model.named_parameters() if not n.startswith("classifier.")]
        head_params = [p for n, p in model.named_parameters() if n.startswith("classifier.")]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": 3e-4},
                {"params": head_params, "lr": 1e-3},
            ],
            weight_decay=1e-2,
        )
        lr_desc = {"backbone_lr": 3e-4, "ctc_head_lr": 1e-3}
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        lr_desc = {"all_params_lr": 1e-3}

    max_epochs = 50
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    # Pre-flight batch-invariance & finite CTC checks
    model.eval()
    ctc_check = nn.CTCLoss(blank=vocab.blank_id, reduction="none", zero_infinity=False)
    with torch.no_grad():
        for name in ["train_eval", "val_csltr"]:
            for batch in loaders[name]:
                lp, _ = model(batch["features"].to(device), batch["feature_lengths"].to(device), batch["feature_mask"].to(device))
                eff = model.get_subsampled_lengths(batch["feature_lengths"].to(device))
                losses = ctc_check(lp, batch["gloss_ids"].to(device), eff, batch["gloss_lengths"].to(device))
                if not torch.isfinite(losses).all():
                    raise RuntimeError(f"Non-finite pre-flight CTC loss on {arm_name}/{name}")

    best_val_loss = float("inf")
    best_val_ter = float("inf")
    best_ter_tiebreak_loss = float("inf")
    best_epoch = 0
    patience = 18
    no_improve_epochs = 0
    history = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.time()

    print(f"\n--- Training {arm_name} (V2 300-D, {lr_desc}) ---")
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_items = 0
        for batch in loaders["train"]:
            feats = batch["features"].to(device)
            f_lens = batch["feature_lengths"].to(device)
            mask = batch["feature_mask"].to(device)
            targets = batch["gloss_ids"].to(device)
            t_lens = batch["gloss_lengths"].to(device)

            optimizer.zero_grad()
            log_probs, _ = model(feats, f_lens, mask)
            loss = model.compute_loss(log_probs, targets, f_lens, t_lens)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite CTC loss at {arm_name} epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            B = feats.size(0)
            train_loss_sum += float(loss.item()) * B
            train_items += B
        scheduler.step()
        avg_train_loss = train_loss_sum / max(train_items, 1)

        vc = base_evaluate_regime(model, loaders["val_csltr"], vocab, device, "regime_1_csltr_val_signer6")["summary"]
        vi = base_evaluate_regime(model, loaders["val_islvt"], vocab, device, "regime_3_islvt_val_sentence_disjoint")["summary"]
        csltr_loss = float(vc["ctc_loss"])
        csltr_ter = float(vc["ter_pct"])
        csltr_em = float(vc["exact_match_pct"])
        int_pct = float(vc["frame_emissions"]["interior_share_of_nonblank_pct"])

        loss_improved = csltr_loss < best_val_loss
        if loss_improved:
            best_val_loss = csltr_loss
        ter_improved = (csltr_ter < best_val_ter) or (csltr_ter == best_val_ter and csltr_loss < best_ter_tiebreak_loss)
        if ter_improved:
            best_val_ter = csltr_ter
            best_ter_tiebreak_loss = csltr_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "arm": arm_name,
                "model_state_dict": model.state_dict(),
                "csltr_val_loss": csltr_loss,
                "csltr_val_ter": csltr_ter,
                "csltr_val_em": csltr_em,
                "lr_config": lr_desc,
                "vocab": vocab.to_dict(),
            }, arm_dir / "stage_a_best.pt")

        if loss_improved or ter_improved:
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        history.append({
            "epoch": epoch,
            "lr_head": round(float(optimizer.param_groups[-1]["lr"]), 6),
            "train_loss": round(avg_train_loss, 4),
            "csltr_val_loss": round(csltr_loss, 4),
            "csltr_val_ter_pct": csltr_ter,
            "csltr_val_em_pct": csltr_em,
            "csltr_val_interior_nonblank_pct": int_pct,
            "islvt_val_in_vocab_loss": vi["ctc_loss"],
            "islvt_val_ter_pct": vi["ter_pct"],
        })
        if epoch % 5 == 0 or ter_improved:
            mark = "*" if ter_improved else " "
            print(
                f"  [{arm_name}] Ep {epoch:02d}/{max_epochs} | TrLoss={avg_train_loss:.4f} | "
                f"ValLoss={csltr_loss:.4f} TER={csltr_ter:5.2f}% EM={csltr_em:4.1f}% Int={int_pct:5.1f}% {mark}",
                flush=True,
            )
        if epoch >= 20 and no_improve_epochs >= patience:
            print(f"  [{arm_name}] Early stopping at epoch {epoch}.")
            break

    train_wall_s = round(time.time() - t_start, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    pd.DataFrame(history).to_csv(LOGS_DIR / f"p12_10_{arm_name}_training_history.csv", index=False)

    # Reload best checkpoint and evaluate all regimes
    best_ckpt = torch.load(arm_dir / "stage_a_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    regimes = [
        ("train_all", loaders["train_eval"]),
        ("train_csltr", loaders["train_csltr"]),
        ("train_islvt", loaders["train_islvt"]),
        ("regime_1_csltr_val_signer6", loaders["val_csltr"]),
        ("regime_2_csltr_test_signer7", loaders["test_csltr"]),
        ("regime_3_islvt_val_sentence_disjoint", loaders["val_islvt"]),
        ("regime_4_islvt_test_sentence_disjoint", loaders["test_islvt"]),
    ]

    summaries = {}
    all_preds = []
    for r_name, ldr in regimes:
        res = base_evaluate_regime(model, ldr, vocab, device, r_name)
        s = res["summary"]
        pr = token_bag_precision_recall(res["predictions"])
        iv = evaluate_in_vocab_subset(res["predictions"])
        s.update(pr)
        s["in_vocab_subset"] = iv
        summaries[r_name] = s
        all_preds.extend(res["predictions"])

    per_signer = compute_per_signer_breakdown(all_preds)
    pd.DataFrame(all_preds).to_csv(LOGS_DIR / f"p12_10_{arm_name}_predictions.csv", index=False)

    return {
        "arm": arm_name,
        "best_epoch": best_epoch,
        "lr_config": lr_desc,
        "training_wall_sec": train_wall_s,
        "peak_gpu_vram_mb": peak_vram_mb,
        "checkpoint": str((arm_dir / "stage_a_best.pt").relative_to(PROJECT_ROOT)),
        "transfer_audit": transfer_audit,
        "regimes": summaries,
        "per_signer": per_signer,
        "predictions": all_preds,
        "model": model,
    }


@torch.no_grad()
def run_grounding_suite_for_model(
    arm_name: str,
    model: MaskedBiGRUCTCModel,
    datasets_map: Dict[str, StageAP128Dataset],
    vocab: StageACleanGlossVocab,
    device: torch.device,
) -> Dict:
    model.eval()
    results = {}

    for r_name, ds in datasets_map.items():
        # 1. Exact CTC alignment & normalized temporal distribution
        bin_argmax = Counter()
        bin_unconstr_lex = Counter()
        bin_forced_lex = Counter()
        bin_viterbi_lex = Counter()
        bin_cap = Counter()

        viterbi_durations = []
        blank_posteriors = []
        lex_posteriors = []
        entropies = []
        com_first, com_mid, com_last = [], [], []
        oov_skipped = 0

        # Per-sample caches for perturbation & boundary probes
        sample_cache = []
        for idx in range(len(ds)):
            item = ds[idx]
            feats_np = item["features"].numpy()
            L = int(item["feature_length"])
            x = item["features"].unsqueeze(0).to(device)
            lens = torch.tensor([L], dtype=torch.long, device=device)
            lp, lg = model(x, lens)
            valid_out = int(model.get_subsampled_lengths(lens).item())
            dec = model.decode_greedy(lg, lens, vocab)[0]
            probs = F.softmax(lg[0, :valid_out, :], dim=-1).cpu().numpy()
            argmax_ids = dec["argmax_ids"]

            for t in range(valid_out):
                b = assign_normalized_time_bin(t, valid_out)
                bin_cap[b] += 1
                bin_unconstr_lex[b] += float(1.0 - probs[t, vocab.blank_id])
                if argmax_ids[t] != vocab.blank_id:
                    bin_argmax[b] += 1

            sample_cache.append((item, feats_np, dec["gloss"], lg[0, :valid_out, :].cpu().numpy()))

            if not item["ctc_loss_eligible"] or item["gloss_length"] == 0:
                oov_skipped += 1
                continue

            tgt_ids = item["gloss_ids"].tolist()
            lp_np = lp[:, 0, :].cpu().numpy()
            fa = ctc_forward_backward_and_viterbi(lp_np, tgt_ids, blank_id=vocab.blank_id)
            blank_posteriors.append(fa["mean_blank_posterior"])
            lex_posteriors.append(fa["mean_lexical_posterior"])
            entropies.append(fa["normalized_alignment_entropy"])

            lex_post_t = fa["lexical_posterior_per_frame"]
            for t in range(valid_out):
                b = assign_normalized_time_bin(t, valid_out)
                bin_forced_lex[b] += float(lex_post_t[t])
            for ta in fa["token_alignments"]:
                viterbi_durations.append(ta["viterbi_duration"])
                for t in range(ta["viterbi_start_frame"], ta["viterbi_end_frame"] + 1):
                    bin_viterbi_lex[assign_normalized_time_bin(t, valid_out)] += 1
            if len(fa["token_alignments"]) >= 2:
                com_first.append(fa["token_alignments"][0]["posterior_com_norm"])
                com_last.append(fa["token_alignments"][-1]["posterior_com_norm"])
                for ta in fa["token_alignments"][1:-1]:
                    com_mid.append(ta["posterior_com_norm"])

        def norm_pct(c: Counter) -> Dict[str, float]:
            tot = sum(c.values())
            return {k: round(c[k] / tot * 100.0, 2) if tot > 0 else 0.0 for k in TIME_BINS}

        # 2. Visual-temporal perturbations (including 5 fixed shuffle seeds)
        def eval_perturbed(feats_arr: np.ndarray, item_ref: Dict) -> Tuple[str, int, Optional[float]]:
            T_f = feats_arr.shape[0]
            xt = torch.tensor(feats_arr, dtype=torch.float32, device=device).unsqueeze(0)
            lt = torch.tensor([T_f], dtype=torch.long, device=device)
            lp_p, lg_p = model(xt, lt)
            dec_p = model.decode_greedy(lg_p, lt, vocab)[0]["gloss"]
            hyp = dec_p.split() if dec_p else []
            ed = levenshtein_tokens(item_ref["canon_tokens"], hyp)
            nll = None
            if item_ref["ctc_loss_eligible"] and item_ref["gloss_length"] > 0:
                eff = int(model.get_subsampled_lengths(lt).item())
                lp_valid = lp_p[:eff, 0, :].cpu().numpy()
                fa_p = ctc_forward_backward_and_viterbi(lp_valid, item_ref["gloss_ids"].tolist(), blank_id=vocab.blank_id)
                nll = fa_p["normalized_log_likelihood"]
            return dec_p, ed, nll

        # Conditions: orig, reversed, constant_mean, zero_vel, + 5 shuffle seeds
        per_sample_records = []
        cond_aggr = defaultdict(lambda: {"eds": [], "refs": [], "nlls": [], "changed": 0, "nll_deltas": [], "ed_deltas": []})

        for idx, (item, feats_np, orig_pred, _) in enumerate(sample_cache):
            sp = feats_np[:, :150]
            ref_len = len(item["canon_tokens"])
            pred_orig, ed_orig, nll_orig = eval_perturbed(feats_np, item)

            single_conds = {
                "A_original": feats_np,
                "C_reversed_recomp_vel": recompute_velocity_np(sp[::-1].copy()),
                "D_constant_mean_pose": recompute_velocity_np(np.repeat(sp.mean(axis=0, keepdims=True), sp.shape[0], axis=0)),
                "E_spatial_only_zero_vel": np.concatenate([sp, np.zeros_like(sp)], axis=-1).astype(np.float32),
            }
            for cname, arr in single_conds.items():
                pr_c, ed_c, nll_c = eval_perturbed(arr, item)
                cond_aggr[cname]["eds"].append(ed_c)
                cond_aggr[cname]["refs"].append(ref_len)
                if pr_c != orig_pred:
                    cond_aggr[cname]["changed"] += 1
                if nll_c is not None and nll_orig is not None:
                    cond_aggr[cname]["nlls"].append(nll_c)
                    cond_aggr[cname]["nll_deltas"].append(nll_c - nll_orig)
                cond_aggr[cname]["ed_deltas"].append(ed_c - ed_orig)

            # 5 shuffle seeds
            shuf_ters_sample = []
            shuf_nll_deltas_sample = []
            for sd in SHUFFLE_SEEDS:
                rng = np.random.default_rng(sd + idx * 17)
                perm = rng.permutation(sp.shape[0])
                arr_s = recompute_velocity_np(sp[perm])
                pr_s, ed_s, nll_s = eval_perturbed(arr_s, item)
                sk = f"B_shuffle_seed_{sd}"
                cond_aggr[sk]["eds"].append(ed_s)
                cond_aggr[sk]["refs"].append(ref_len)
                if pr_s != orig_pred:
                    cond_aggr[sk]["changed"] += 1
                if nll_s is not None and nll_orig is not None:
                    cond_aggr[sk]["nlls"].append(nll_s)
                    cond_aggr[sk]["nll_deltas"].append(nll_s - nll_orig)
                    shuf_nll_deltas_sample.append(nll_s - nll_orig)
                cond_aggr[sk]["ed_deltas"].append(ed_s - ed_orig)
                shuf_ters_sample.append(ed_s)

            per_sample_records.append({
                "sample_id": item["sample_id"],
                "ref_len": ref_len,
                "orig_ed": ed_orig,
                "orig_norm_ll": nll_orig,
                "orig_pred": orig_pred,
                "mean_shuffle_ed": round(float(np.mean(shuf_ters_sample)), 4),
                "mean_shuffle_ll_delta": round(float(np.mean(shuf_nll_deltas_sample)), 4) if shuf_nll_deltas_sample else None,
            })

        cond_summary = {}
        for cname, d in cond_aggr.items():
            n_c = len(d["eds"])
            ter_c = sum(d["eds"]) / max(sum(d["refs"]), 1) * 100.0
            cond_summary[cname] = {
                "n": n_c,
                "ter_pct": round(ter_c, 2),
                "changed_vs_orig_pct": round(d["changed"] / max(n_c, 1) * 100.0, 2),
                "norm_ll": mean_and_ci95(d["nlls"]),
                "delta_norm_ll_vs_orig": mean_and_ci95(d["nll_deltas"]),
                "delta_ed_vs_orig": mean_and_ci95(d["ed_deltas"]),
            }

        # Aggregate across the 5 shuffle seeds
        shuf_ters = [cond_summary[f"B_shuffle_seed_{sd}"]["ter_pct"] for sd in SHUFFLE_SEEDS]
        shuf_changed = [cond_summary[f"B_shuffle_seed_{sd}"]["changed_vs_orig_pct"] for sd in SHUFFLE_SEEDS]
        shuf_ll_means = [cond_summary[f"B_shuffle_seed_{sd}"]["delta_norm_ll_vs_orig"]["mean"] for sd in SHUFFLE_SEEDS if cond_summary[f"B_shuffle_seed_{sd}"]["delta_norm_ll_vs_orig"]["mean"] is not None]
        cond_summary["B_shuffled_5seeds_agg"] = {
            "seeds": SHUFFLE_SEEDS,
            "ter_mean_pct": round(float(np.mean(shuf_ters)), 2),
            "ter_std_pct": round(float(np.std(shuf_ters, ddof=1)), 2),
            "delta_ter_vs_orig_pp": round(float(np.mean(shuf_ters)) - cond_summary["A_original"]["ter_pct"], 2),
            "changed_mean_pct": round(float(np.mean(shuf_changed)), 2),
            "delta_norm_ll_mean_across_seeds": round(float(np.mean(shuf_ll_means)), 4) if shuf_ll_means else None,
            "delta_norm_ll_std_across_seeds": round(float(np.std(shuf_ll_means, ddof=1)), 4) if len(shuf_ll_means) > 1 else None,
        }

        # 3. Boundary dependence probes
        boundary_summary = {}
        for bname in ["prepend_4", "append_4", "prepend_4_append_4", "crop_start2_end2"]:
            b_changed = 0
            b_at_t0, b_mid, b_tm1 = 0, 0, 0
            b_ll_deltas = []
            for idx, (item, feats_np, orig_pred, _) in enumerate(sample_cache):
                sp = feats_np[:, :150]
                if sp.shape[0] <= 6 and bname == "crop_start2_end2":
                    continue
                if bname == "prepend_4":
                    sp_b = np.concatenate([np.repeat(sp[:1], 4, axis=0), sp], axis=0)
                elif bname == "append_4":
                    sp_b = np.concatenate([sp, np.repeat(sp[-1:], 4, axis=0)], axis=0)
                elif bname == "prepend_4_append_4":
                    sp_b = np.concatenate([np.repeat(sp[:1], 4, axis=0), sp, np.repeat(sp[-1:], 4, axis=0)], axis=0)
                else:
                    sp_b = sp[2:-2]
                arr_b = recompute_velocity_np(sp_b)
                xt = torch.tensor(arr_b, dtype=torch.float32, device=device).unsqueeze(0)
                lt = torch.tensor([arr_b.shape[0]], dtype=torch.long, device=device)
                lp_b, lg_b = model(xt, lt)
                dec_b = model.decode_greedy(lg_b, lt, vocab)[0]
                if dec_b["gloss"] != orig_pred:
                    b_changed += 1
                aids = dec_b["argmax_ids"]
                vo = len(aids)
                for t_i, tok in enumerate(aids):
                    if tok != vocab.blank_id:
                        if t_i == 0:
                            b_at_t0 += 1
                        elif t_i >= vo - 2:
                            b_tm1 += 1
                        else:
                            b_mid += 1
                if item["ctc_loss_eligible"] and item["gloss_length"] > 0 and per_sample_records[idx]["orig_norm_ll"] is not None:
                    fa_b = ctc_forward_backward_and_viterbi(lp_b[:vo, 0, :].cpu().numpy(), item["gloss_ids"].tolist(), blank_id=vocab.blank_id)
                    b_ll_deltas.append(fa_b["normalized_log_likelihood"] - per_sample_records[idx]["orig_norm_ll"])

            boundary_summary[bname] = {
                "decoded_changed_pct": round(b_changed / max(len(sample_cache), 1) * 100.0, 2),
                "argmax_at_t0": b_at_t0,
                "argmax_at_interior": b_mid,
                "argmax_at_last2": b_tm1,
                "delta_norm_ll": mean_and_ci95(b_ll_deltas),
            }

        results[r_name] = {
            "sample_count": len(ds),
            "oov_skipped_from_forced_align": oov_skipped,
            "forced_alignment": {
                "mean_blank_posterior_pct": round(float(np.mean(blank_posteriors) * 100.0), 2) if blank_posteriors else None,
                "mean_lexical_posterior_pct": round(float(np.mean(lex_posteriors) * 100.0), 2) if lex_posteriors else None,
                "mean_normalized_entropy": round(float(np.mean(entropies)), 4) if entropies else None,
                "viterbi_duration_mean": round(float(np.mean(viterbi_durations)), 3) if viterbi_durations else None,
                "viterbi_duration_max": int(max(viterbi_durations)) if viterbi_durations else None,
                "multi_token_com_norm": {
                    "first": round(float(np.mean(com_first)), 4) if com_first else None,
                    "middle": round(float(np.mean(com_mid)), 4) if com_mid else None,
                    "last": round(float(np.mean(com_last)), 4) if com_last else None,
                },
            },
            "temporal_bins": {
                "capacity_frames": {k: int(bin_cap[k]) for k in TIME_BINS},
                "argmax_nonblank_share_pct": norm_pct(bin_argmax),
                "unconstrained_lex_mass_share_pct": norm_pct(bin_unconstr_lex),
                "forced_alignment_lex_mass_share_pct": norm_pct(bin_forced_lex),
                "viterbi_lex_share_pct": norm_pct(bin_viterbi_lex),
            },
            "perturbations": cond_summary,
            "boundary_probes": boundary_summary,
            "per_sample": per_sample_records,
        }
    return results


def compute_paired_control_vs_treatment(ctrl_res: Dict, treat_res: Dict) -> Dict:
    paired = {}
    for r_name in ["regime_1_csltr_val_signer6", "regime_2_csltr_test_signer7", "regime_3_islvt_val_sentence_disjoint", "regime_4_islvt_test_sentence_disjoint"]:
        c_preds = [p for p in ctrl_res["predictions"] if p["regime"] == r_name]
        t_preds = [p for p in treat_res["predictions"] if p["regime"] == r_name]
        c_map = {p["sample_id"]: p for p in c_preds}
        t_map = {p["sample_id"]: p for p in t_preds}
        ed_deltas = []
        conf_deltas = []
        treat_better = 0
        ctrl_better = 0
        tied = 0
        for sid, cp in c_map.items():
            tp = t_map[sid]
            d_ed = int(tp["edit_distance_canonical"]) - int(cp["edit_distance_canonical"])
            ed_deltas.append(d_ed)
            conf_deltas.append(float(tp["confidence"]) - float(cp["confidence"]))
            if d_ed < 0:
                treat_better += 1
            elif d_ed > 0:
                ctrl_better += 1
            else:
                tied += 1
        paired[r_name] = {
            "sample_count": len(ed_deltas),
            "treatment_minus_control_edit_dist": mean_and_ci95(ed_deltas),
            "treatment_minus_control_conf": mean_and_ci95(conf_deltas),
            "treatment_better_count": treat_better,
            "control_better_count": ctrl_better,
            "tied_count": tied,
        }
    return paired


def main():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    P12_10_DIR.mkdir(parents=True, exist_ok=True)

    hashes_start = verify_protected_checkpoints()
    print("Verified protected checkpoint hashes (start):", hashes_start)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = StageACleanGlossVocab.from_dict(json.loads(VOCAB_PATH.read_text(encoding="utf-8")))

    # Shared V2 datasets & DataLoaders
    ds_train = StageAP128Dataset(MANIFEST_PATH, "train", vocab, require_in_vocab_for_ctc=True, feature_col="feature_path_v2")
    ds_train_csltr = StageAP128Dataset(MANIFEST_PATH, "train", vocab, dataset_source="isl_csltr", require_in_vocab_for_ctc=True, feature_col="feature_path_v2")
    ds_train_islvt = StageAP128Dataset(MANIFEST_PATH, "train", vocab, dataset_source="islvt", require_in_vocab_for_ctc=True, feature_col="feature_path_v2")
    ds_val_csltr = StageAP128Dataset(MANIFEST_PATH, "val", vocab, dataset_source="isl_csltr", require_in_vocab_for_ctc=True, feature_col="feature_path_v2")
    ds_test_csltr = StageAP128Dataset(MANIFEST_PATH, "test", vocab, dataset_source="isl_csltr", require_in_vocab_for_ctc=False, feature_col="feature_path_v2")
    ds_val_islvt = StageAP128Dataset(MANIFEST_PATH, "val", vocab, dataset_source="islvt", require_in_vocab_for_ctc=False, feature_col="feature_path_v2")
    ds_test_islvt = StageAP128Dataset(MANIFEST_PATH, "test", vocab, dataset_source="islvt", require_in_vocab_for_ctc=False, feature_col="feature_path_v2")

    batch_size = 16
    g_ctrl = torch.Generator().manual_seed(42)
    loaders_ctrl = {
        "train": DataLoader(ds_train, batch_size=batch_size, shuffle=True, generator=g_ctrl, collate_fn=collate_stage_a_p12_8),
        "train_eval": DataLoader(ds_train, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8),
        "train_csltr": DataLoader(ds_train_csltr, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8),
        "train_islvt": DataLoader(ds_train_islvt, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8),
        "val_csltr": DataLoader(ds_val_csltr, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8),
        "test_csltr": DataLoader(ds_test_csltr, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8),
        "val_islvt": DataLoader(ds_val_islvt, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8),
        "test_islvt": DataLoader(ds_test_islvt, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a_p12_8),
    }

    ctrl_res = train_stage_a_run("control_v2", vocab, loaders_ctrl, device, pretrained_ckpt_path=None)

    g_treat = torch.Generator().manual_seed(42)
    loaders_treat = dict(loaders_ctrl)
    loaders_treat["train"] = DataLoader(ds_train, batch_size=batch_size, shuffle=True, generator=g_treat, collate_fn=collate_stage_a_p12_8)
    treat_res = train_stage_a_run("treatment_v2_pretrained", vocab, loaders_treat, device, pretrained_ckpt_path=ISOLATED_CKPT_PATH)

    paired_cmp = compute_paired_control_vs_treatment(ctrl_res, treat_res)

    eval_datasets = {
        "regime_1_csltr_val_signer6": ds_val_csltr,
        "regime_2_csltr_test_signer7": ds_test_csltr,
        "regime_3_islvt_val_sentence_disjoint": ds_val_islvt,
        "regime_4_islvt_test_sentence_disjoint": ds_test_islvt,
    }
    print("\nRunning Phase 12.9 Multi-Seed Grounding Suite on Control vs Treatment ...")
    t_g = time.time()
    ctrl_grounding = run_grounding_suite_for_model("control_v2", ctrl_res["model"], eval_datasets, vocab, device)
    treat_grounding = run_grounding_suite_for_model("treatment_v2_pretrained", treat_res["model"], eval_datasets, vocab, device)
    grounding_wall_s = round(time.time() - t_g, 2)

    # Strip heavy per_sample list from concise summary JSON, keep detailed JSON separately
    def strip_per_sample(g: Dict) -> Dict:
        return {rk: {k: v for k, v in rv.items() if k != "per_sample"} for rk, rv in g.items()}

    comparison_payload = {
        "control_v2": {
            "best_epoch": ctrl_res["best_epoch"],
            "lr_config": ctrl_res["lr_config"],
            "training_wall_sec": ctrl_res["training_wall_sec"],
            "peak_gpu_vram_mb": ctrl_res["peak_gpu_vram_mb"],
            "checkpoint": ctrl_res["checkpoint"],
            "regimes": ctrl_res["regimes"],
            "per_signer": ctrl_res["per_signer"],
        },
        "treatment_v2_pretrained": {
            "best_epoch": treat_res["best_epoch"],
            "lr_config": treat_res["lr_config"],
            "training_wall_sec": treat_res["training_wall_sec"],
            "peak_gpu_vram_mb": treat_res["peak_gpu_vram_mb"],
            "checkpoint": treat_res["checkpoint"],
            "transfer_audit_summary": {
                k: v for k, v in (treat_res["transfer_audit"] or {}).items() if k != "shape_checks"
            },
            "regimes": treat_res["regimes"],
            "per_signer": treat_res["per_signer"],
        },
        "paired_control_vs_treatment": paired_cmp,
        "grounding_wall_sec": grounding_wall_s,
        "grounding_comparison": {
            "control_v2": strip_per_sample(ctrl_grounding),
            "treatment_v2_pretrained": strip_per_sample(treat_grounding),
        },
    }
    (LOGS_DIR / "p12_10_controlled_comparison_results.json").write_text(
        json.dumps(comparison_payload, indent=2), encoding="utf-8"
    )
    (LOGS_DIR / "p12_10_grounding_per_sample_details.json").write_text(
        json.dumps({"control_v2": ctrl_grounding, "treatment_v2_pretrained": treat_grounding}, indent=2),
        encoding="utf-8",
    )

    print("\n=== CONTROL (V2 Random) vs TREATMENT (V2 Pretrained) — 4 REGIMES ===")
    for r_name in [
        "train_all",
        "regime_1_csltr_val_signer6",
        "regime_2_csltr_test_signer7",
        "regime_3_islvt_val_sentence_disjoint",
        "regime_4_islvt_test_sentence_disjoint",
    ]:
        cs = ctrl_res["regimes"][r_name]
        ts = treat_res["regimes"][r_name]
        print(
            f"  {r_name:38s} | CTRL: TER={cs['ter_pct']:6.2f}% EM={cs['exact_match_pct']:5.2f}% Loss={str(cs['ctc_loss']):7s} Int={cs['frame_emissions']['interior_share_of_nonblank_pct']:5.1f}% "
            f"| TREAT: TER={ts['ter_pct']:6.2f}% EM={ts['exact_match_pct']:5.2f}% Loss={str(ts['ctc_loss']):7s} Int={ts['frame_emissions']['interior_share_of_nonblank_pct']:5.1f}%"
        )

    hashes_end = verify_protected_checkpoints()
    assert hashes_start == hashes_end
    print("\nProtected checkpoints verified bitwise unchanged after Phase 12.10.")


if __name__ == "__main__":
    main()
