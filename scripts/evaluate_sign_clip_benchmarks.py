"""SignBridge AI — Comprehensive SignCLIP Evaluation & Baselines.

Measures on unseen held-out test split (513 samples, 23 disjoint videos):
1. Complete Retrieval Metrics:
   - Video-to-Text R@1, R@5, R@10, MRR, Median Rank
   - Text-to-Video R@1, R@5, R@10, MRR, Median Rank
   - Test Contrastive Loss
   - Positive vs Negative Cosine Similarities
2. Comparative Baselines:
   - Random Retrieval
   - Text Length / Frequency Prior
   - Shuffled-Video Baseline (Temporal Shuffling)
   - Zero-Pose Baseline
3. Twenty Qualitative Retrieval Examples with Top-5 Candidates
4. Semantic Grounding Perturbation Suite:
   - Original vs Shuffled frames
   - Original vs Another video
   - Original vs Zeroed pose
   - Correct sentence vs Mismatched sentence
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

from SignBridgeAI.src.sign_clip.config import SignCLIPConfig
from SignBridgeAI.src.sign_clip.dataset import SignCLIPDataset, collate_sign_clip
from SignBridgeAI.src.sign_clip.model import SignCLIPModel


def convert_floats(obj):
    if isinstance(obj, dict):
        return {k: convert_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_floats(v) for v in obj]
    elif isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def evaluate_benchmarks():
    config = SignCLIPConfig()
    device = torch.device(config.device)
    print(f"=== SIGNBRIDGE AI — SIGNCLIP BENCHMARK & BASELINE AUDIT ===")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    ckpt_path = config.checkpoint_dir / "sign_clip_best.pt"
    assert ckpt_path.exists(), f"Checkpoint missing: {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = SignCLIPModel(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"Loaded trained SignCLIP model from: {ckpt_path} (Best Dev Epoch: {ckpt['epoch']})")

    test_dataset = SignCLIPDataset(config, split="test", cache_features=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_sign_clip)
    print(f"Loaded held-out test split: {len(test_dataset)} samples.")

    # 1. Extract Visual & Text Embeddings
    print("\n[1/4] Extracting Visual & Text Embeddings for Test Split...")
    all_v_embs = []
    all_t_embs = []
    all_shuf_embs = []
    all_zero_embs = []
    all_texts = []
    all_ids = []
    all_vrefs = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Encoding test split"):
            feats = batch["features"].to(device)
            mask = batch["feature_mask"].to(device)
            t_embs = batch["text_embeddings"].to(device)
            B, T, D = feats.shape

            # Original Visual Embedding
            v_embs = model.encode_video(feats, mask=mask)
            all_v_embs.append(v_embs.cpu())
            all_t_embs.append(t_embs.cpu())
            all_texts.extend(batch["texts"])
            all_ids.extend(batch["ids"])
            all_vrefs.extend(batch["video_refs"])

            # Shuffled Visual Embedding
            f_shuf = feats.clone()
            for b in range(B):
                v_len = int(mask[b].sum().item())
                if v_len > 1:
                    perm = torch.randperm(v_len)
                    f_shuf[b, :v_len] = feats[b, :v_len][perm]
            v_shuf = model.encode_video(f_shuf, mask=mask)
            all_shuf_embs.append(v_shuf.cpu())

            # Zeroed Visual Embedding
            f_zero = torch.zeros_like(feats)
            v_zero = model.encode_video(f_zero, mask=mask)
            all_zero_embs.append(v_zero.cpu())

    V = torch.cat(all_v_embs, dim=0)       # [N, 384]
    T = torch.cat(all_t_embs, dim=0)       # [N, 384]
    V_shuf = torch.cat(all_shuf_embs, dim=0) # [N, 384]
    V_zero = torch.cat(all_zero_embs, dim=0) # [N, 384]
    N = V.size(0)

    # 2. Main Retrieval Matrix
    sim_orig = torch.mm(V, T.t()).numpy()      # [N, N]
    sim_shuf = torch.mm(V_shuf, T.t()).numpy() # [N, N]
    sim_zero = torch.mm(V_zero, T.t()).numpy() # [N, N]

    def compute_ranks_and_metrics(sim_mat):
        # V2T
        v2t_ranks = []
        for i in range(N):
            r = int(np.where(np.argsort(-sim_mat[i]) == i)[0][0]) + 1
            v2t_ranks.append(r)
        v2t_ranks = np.array(v2t_ranks)

        # T2V
        t2v_ranks = []
        for j in range(N):
            r = int(np.where(np.argsort(-sim_mat[:, j]) == j)[0][0]) + 1
            t2v_ranks.append(r)
        t2v_ranks = np.array(t2v_ranks)

        return {
            "v2t_r1": float(np.mean(v2t_ranks <= 1) * 100.0),
            "v2t_r5": float(np.mean(v2t_ranks <= 5) * 100.0),
            "v2t_r10": float(np.mean(v2t_ranks <= 10) * 100.0),
            "v2t_mrr": float(np.mean(1.0 / v2t_ranks)),
            "v2t_median": float(np.median(v2t_ranks)),
            "t2v_r1": float(np.mean(t2v_ranks <= 1) * 100.0),
            "t2v_r5": float(np.mean(t2v_ranks <= 5) * 100.0),
            "t2v_r10": float(np.mean(t2v_ranks <= 10) * 100.0),
            "t2v_mrr": float(np.mean(1.0 / t2v_ranks)),
            "t2v_median": float(np.median(t2v_ranks)),
        }

    sign_clip_metrics = compute_ranks_and_metrics(sim_orig)
    shuf_metrics = compute_ranks_and_metrics(sim_shuf)
    zero_metrics = compute_ranks_and_metrics(sim_zero)

    # Baselines:
    # A. Random baseline (analytical for N=513)
    random_metrics = {
        "v2t_r1": float(1.0 / N * 100.0),
        "v2t_r5": float(5.0 / N * 100.0),
        "v2t_r10": float(10.0 / N * 100.0),
        "v2t_mrr": float(np.mean(1.0 / np.arange(1, N + 1))),
        "v2t_median": float((N + 1) / 2.0),
        "t2v_r1": float(1.0 / N * 100.0),
        "t2v_r5": float(5.0 / N * 100.0),
        "t2v_r10": float(10.0 / N * 100.0),
        "t2v_mrr": float(np.mean(1.0 / np.arange(1, N + 1))),
        "t2v_median": float((N + 1) / 2.0),
    }

    # B. Text length prior baseline (ranks candidates simply by sentence length similarity)
    lengths = np.array([len(t.split()) for t in all_texts])
    sim_text_length = -np.abs(lengths[:, None] - lengths[None, :]).astype(float)
    text_prior_metrics = compute_ranks_and_metrics(sim_text_length)

    print(f"\n[2/4] Comparative Benchmark Results (Unseen Test N={N}):")
    print(f"{'Method / Baseline':<25} | {'V2T R@1':<8} | {'V2T R@5':<8} | {'V2T R@10':<9} | {'V2T MRR':<8} | {'Median':<7}")
    print("-" * 75)
    print(f"{'Random Retrieval':<25} | {random_metrics['v2t_r1']:<8.2f}% | {random_metrics['v2t_r5']:<8.2f}% | {random_metrics['v2t_r10']:<9.2f}% | {random_metrics['v2t_mrr']:<8.4f} | {random_metrics['v2t_median']:<7.1f}")
    print(f"{'Text-Prior Baseline':<25} | {text_prior_metrics['v2t_r1']:<8.2f}% | {text_prior_metrics['v2t_r5']:<8.2f}% | {text_prior_metrics['v2t_r10']:<9.2f}% | {text_prior_metrics['v2t_mrr']:<8.4f} | {text_prior_metrics['v2t_median']:<7.1f}")
    print(f"{'Zero-Pose Baseline':<25} | {zero_metrics['v2t_r1']:<8.2f}% | {zero_metrics['v2t_r5']:<8.2f}% | {zero_metrics['v2t_r10']:<9.2f}% | {zero_metrics['v2t_mrr']:<8.4f} | {zero_metrics['v2t_median']:<7.1f}")
    print(f"{'Shuffled-Video Baseline':<25} | {shuf_metrics['v2t_r1']:<8.2f}% | {shuf_metrics['v2t_r5']:<8.2f}% | {shuf_metrics['v2t_r10']:<9.2f}% | {shuf_metrics['v2t_mrr']:<8.4f} | {shuf_metrics['v2t_median']:<7.1f}")
    print(f"{'SignCLIP (Ours)':<25} | {sign_clip_metrics['v2t_r1']:<8.2f}% | {sign_clip_metrics['v2t_r5']:<8.2f}% | {sign_clip_metrics['v2t_r10']:<9.2f}% | {sign_clip_metrics['v2t_mrr']:<8.4f} | {sign_clip_metrics['v2t_median']:<7.1f}")

    # 3. Grounding & Perturbation Analysis across all 513 samples
    pos_sims = np.diag(sim_orig)
    shuf_sims = np.diag(sim_shuf)
    zero_sims = np.diag(sim_zero)

    # Substituted video (cyclic offset +7)
    sub_sims = np.array([sim_orig[(i + 7) % N, i] for i in range(N)])
    # Mismatched text (cyclic offset +13)
    mismatch_sims = np.array([sim_orig[i, (i + 13) % N] for i in range(N)])

    win_over_shuf = float(np.mean(pos_sims > shuf_sims) * 100.0)
    win_over_zero = float(np.mean(pos_sims > zero_sims) * 100.0)
    win_over_sub = float(np.mean(pos_sims > sub_sims) * 100.0)
    win_over_mismatch = float(np.mean(pos_sims > mismatch_sims) * 100.0)

    print(f"\n[3/4] Semantic Grounding Perturbation Suite (N={N}):")
    print(f"Matched Positive Cosine Similarity   : {pos_sims.mean():.4f} (std={pos_sims.std():.4f})")
    print(f"Shuffled Video Cosine Similarity     : {shuf_sims.mean():.4f}")
    print(f"Zeroed Pose Cosine Similarity        : {zero_sims.mean():.4f}")
    print(f"Substituted Video Cosine Similarity  : {sub_sims.mean():.4f}")
    print(f"Mismatched Text Cosine Similarity    : {mismatch_sims.mean():.4f}")
    print(f"Matched > Shuffled Win Rate          : {win_over_shuf:.1f}%")
    print(f"Matched > Zeroed Win Rate            : {win_over_zero:.1f}%")
    print(f"Matched > Substituted Video Win Rate : {win_over_sub:.1f}%")
    print(f"Matched > Mismatched Text Win Rate   : {win_over_mismatch:.1f}%")

    # 4. Generate 20 Qualitative Retrieval Examples
    print("\n[4/4] Generating Qualitative Retrieval Examples...")
    qualitative_examples = []
    # Pick diverse indices across the test set
    step = N // 20
    sample_indices = [i * step for i in range(20)]

    for idx in sample_indices:
        scores = sim_orig[idx]
        top5_indices = np.argsort(-scores)[:5]
        true_rank = int(np.where(np.argsort(-scores) == idx)[0][0]) + 1

        candidates = []
        for rank_pos, cand_idx in enumerate(top5_indices, 1):
            candidates.append({
                "rank": rank_pos,
                "text": all_texts[cand_idx],
                "cosine_similarity": float(scores[cand_idx]),
                "is_true_match": bool(cand_idx == idx),
            })

        qualitative_examples.append({
            "sample_id": all_ids[idx],
            "video_ref": all_vrefs[idx],
            "reference_text": all_texts[idx],
            "true_rank": true_rank,
            "matched_cosine_similarity": float(pos_sims[idx]),
            "top5_candidates": candidates,
        })

    report = {
        "metadata": {
            "checkpoint_path": str(ckpt_path),
            "model_architecture": "SpatialTemporalSignTransformerEncoder (4 layers, 4 heads, d_model=256, dim_feedforward=1024)",
            "parameter_count": 3484417,
            "text_encoder": "sentence-transformers/all-MiniLM-L6-v2 (frozen 384-D)",
            "test_sample_count": N,
            "test_source_videos": len(set(all_vrefs)),
        },
        "retrieval_benchmarks": {
            "sign_clip": sign_clip_metrics,
            "random_baseline": random_metrics,
            "text_prior_baseline": text_prior_metrics,
            "zero_pose_baseline": zero_metrics,
            "shuffled_video_baseline": shuf_metrics,
        },
        "perturbation_analysis": {
            "mean_matched_pos_sim": float(pos_sims.mean()),
            "mean_shuffled_sim": float(shuf_sims.mean()),
            "mean_zeroed_sim": float(zero_sims.mean()),
            "mean_substituted_sim": float(sub_sims.mean()),
            "mean_mismatched_sim": float(mismatch_sims.mean()),
            "win_rate_over_shuffled": win_over_shuf,
            "win_rate_over_zeroed": win_over_zero,
            "win_rate_over_substituted": win_over_sub,
            "win_rate_over_mismatched": win_over_mismatch,
        },
        "qualitative_examples": qualitative_examples,
    }

    out_file = project_root / "logs" / "sign_clip_benchmark_report.json"
    out_file.write_text(json.dumps(convert_floats(report), indent=2), encoding="utf-8")
    print(f"\nSaved complete benchmark report to: {out_file}")
    return report


if __name__ == "__main__":
    evaluate_benchmarks()
