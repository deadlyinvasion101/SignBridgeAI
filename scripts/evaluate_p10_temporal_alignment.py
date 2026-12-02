"""SignBridge AI — P10: Comprehensive Evaluation of Temporal Semantic Alignment.

Compares:
1. Six Systems / Baselines:
   - Random Retrieval
   - Text-Length Prior Baseline
   - Zero-Pose Baseline
   - Shuffled-Video Baseline
   - Original SignCLIP (Global Mean Pooling)
   - New Temporal-Attention SignCLIP (Learned Query Cross-Attention)
2. Rigorous Temporal Sensitivity Suite:
   - Original vs Shuffled frames
   - Original vs Reversed frames
   - Original vs Substituted videos
   - Original vs Zeroed poses
3. Source-Video Broadcast Analysis:
   - Measures semantic caption correlation within same source broadcasts vs across broadcasts.
4. Twenty-Five Qualitative Retrieval Examples.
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


def compute_metrics(sim_mat):
    N = sim_mat.shape[0]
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
        "ranks_v2t": v2t_ranks,
    }


def evaluate_p10():
    config = SignCLIPConfig()
    device = torch.device(config.device)
    print(f"=== SIGNBRIDGE AI — P10 TEMPORAL ALIGNMENT EVALUATION ===")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Load Test Dataset
    test_dataset = SignCLIPDataset(config, split="test", cache_features=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_sign_clip)
    N = len(test_dataset)
    print(f"Test samples: {N} across {len(set(s['video_ref'] for s in test_dataset.samples))} source videos.")

    # 1. Load Model A: Original Mean-Pooling Checkpoint
    ckpt_a_path = config.checkpoint_dir / "sign_clip_best.pt"
    assert ckpt_a_path.exists(), f"Model A missing: {ckpt_a_path}"
    cfg_a = SignCLIPConfig(pooling_type="mean")
    model_a = SignCLIPModel(cfg_a)
    ckpt_a = torch.load(ckpt_a_path, map_location="cpu", weights_only=False)
    model_a.load_state_dict(ckpt_a["model_state_dict"])
    model_a.to(device)
    model_a.eval()
    print(f"Loaded Model A (Mean Pooling, Best Dev Epoch: {ckpt_a.get('epoch', 'N/A')})")

    # 2. Load Model B: Temporal-Attention Pooling Checkpoint
    ckpt_b_path = config.checkpoint_dir / "sign_clip_temporal_attn_best.pt"
    assert ckpt_b_path.exists(), f"Model B missing: {ckpt_b_path}"
    cfg_b = SignCLIPConfig(pooling_type="temporal_attention")
    model_b = SignCLIPModel(cfg_b)
    ckpt_b = torch.load(ckpt_b_path, map_location="cpu", weights_only=False)
    model_b.load_state_dict(ckpt_b["model_state_dict"])
    model_b.to(device)
    model_b.eval()
    print(f"Loaded Model B (Temporal Query Attention, Best Dev Epoch: {ckpt_b.get('epoch', 'N/A')})")

    # 3. Extract Representations & Perturbations for Both Models
    print("\n[1/4] Extracting embeddings and perturbation representations...")
    v_embs_a, v_embs_b = [], []
    v_shuf_a, v_shuf_b = [], []
    v_rev_a, v_rev_b = [], []
    v_zero_a, v_zero_b = [], []
    t_embs = []
    all_texts, all_ids, all_vrefs = [], [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Encoding test split"):
            feats = batch["features"].to(device)
            mask = batch["feature_mask"].to(device)
            t_batch = batch["text_embeddings"].to(device)
            B, T, D = feats.shape

            # Original
            v_a = model_a.encode_video(feats, mask=mask)
            v_b = model_b.encode_video(feats, mask=mask)
            v_embs_a.append(v_a.cpu())
            v_embs_b.append(v_b.cpu())
            t_embs.append(t_batch.cpu())
            all_texts.extend(batch["texts"])
            all_ids.extend(batch["ids"])
            all_vrefs.extend(batch["video_refs"])

            # Shuffled
            f_shuf = feats.clone()
            for b in range(B):
                v_len = int(mask[b].sum().item())
                if v_len > 1:
                    perm = torch.randperm(v_len)
                    f_shuf[b, :v_len] = feats[b, :v_len][perm]
            v_shuf_a.append(model_a.encode_video(f_shuf, mask=mask).cpu())
            v_shuf_b.append(model_b.encode_video(f_shuf, mask=mask).cpu())

            # Reversed
            f_rev = feats.clone()
            for b in range(B):
                v_len = int(mask[b].sum().item())
                if v_len > 1:
                    f_rev[b, :v_len] = torch.flip(feats[b, :v_len], dims=[0])
            v_rev_a.append(model_a.encode_video(f_rev, mask=mask).cpu())
            v_rev_b.append(model_b.encode_video(f_rev, mask=mask).cpu())

            # Zeroed
            f_zero = torch.zeros_like(feats)
            v_zero_a.append(model_a.encode_video(f_zero, mask=mask).cpu())
            v_zero_b.append(model_b.encode_video(f_zero, mask=mask).cpu())

    T_all = torch.cat(t_embs, dim=0)
    VA = torch.cat(v_embs_a, dim=0)
    VB = torch.cat(v_embs_b, dim=0)

    VA_shuf = torch.cat(v_shuf_a, dim=0)
    VB_shuf = torch.cat(v_shuf_b, dim=0)

    VA_rev = torch.cat(v_rev_a, dim=0)
    VB_rev = torch.cat(v_rev_b, dim=0)

    VA_zero = torch.cat(v_zero_a, dim=0)
    VB_zero = torch.cat(v_zero_b, dim=0)

    # 4. Compute Similarity Matrices
    sim_a = torch.mm(VA, T_all.t()).numpy()
    sim_b = torch.mm(VB, T_all.t()).numpy()

    sim_a_shuf = torch.mm(VA_shuf, T_all.t()).numpy()
    sim_b_shuf = torch.mm(VB_shuf, T_all.t()).numpy()

    sim_a_rev = torch.mm(VA_rev, T_all.t()).numpy()
    sim_b_rev = torch.mm(VB_rev, T_all.t()).numpy()

    sim_a_zero = torch.mm(VA_zero, T_all.t()).numpy()
    sim_b_zero = torch.mm(VB_zero, T_all.t()).numpy()

    # 5. Benchmark Performance Metrics
    metrics_a = compute_metrics(sim_a)
    metrics_b = compute_metrics(sim_b)

    metrics_shuf_a = compute_metrics(sim_a_shuf)
    metrics_shuf_b = compute_metrics(sim_b_shuf)

    metrics_zero_b = compute_metrics(sim_b_zero)

    # Random baseline
    metrics_random = {
        "v2t_r1": 1.0 / N * 100.0,
        "v2t_r5": 5.0 / N * 100.0,
        "v2t_r10": 10.0 / N * 100.0,
        "v2t_mrr": float(np.mean(1.0 / np.arange(1, N + 1))),
        "v2t_median": float((N + 1) / 2.0),
        "t2v_r1": 1.0 / N * 100.0,
        "t2v_r5": 5.0 / N * 100.0,
        "t2v_r10": 10.0 / N * 100.0,
        "t2v_mrr": float(np.mean(1.0 / np.arange(1, N + 1))),
        "t2v_median": float((N + 1) / 2.0),
    }

    # Text length prior baseline
    lengths = np.array([len(t.split()) for t in all_texts])
    sim_length = -np.abs(lengths[:, None] - lengths[None, :]).astype(float)
    metrics_length_prior = compute_metrics(sim_length)

    print(f"\n[2/4] Comparative Benchmark Table (Held-Out Test N={N}):")
    print(f"{'Method / Baseline':<35} | {'V2T R@1':<8} | {'V2T R@5':<8} | {'V2T R@10':<9} | {'V2T MRR':<8} | {'Median':<7}")
    print("-" * 85)
    print(f"{'1. Random Retrieval':<35} | {metrics_random['v2t_r1']:<8.2f}% | {metrics_random['v2t_r5']:<8.2f}% | {metrics_random['v2t_r10']:<9.2f}% | {metrics_random['v2t_mrr']:<8.4f} | {metrics_random['v2t_median']:<7.1f}")
    print(f"{'2. Zero-Pose Baseline':<35} | {metrics_zero_b['v2t_r1']:<8.2f}% | {metrics_zero_b['v2t_r5']:<8.2f}% | {metrics_zero_b['v2t_r10']:<9.2f}% | {metrics_zero_b['v2t_mrr']:<8.4f} | {metrics_zero_b['v2t_median']:<7.1f}")
    print(f"{'3. Shuffled-Video Baseline (Model B)':<35} | {metrics_shuf_b['v2t_r1']:<8.2f}% | {metrics_shuf_b['v2t_r5']:<8.2f}% | {metrics_shuf_b['v2t_r10']:<9.2f}% | {metrics_shuf_b['v2t_mrr']:<8.4f} | {metrics_shuf_b['v2t_median']:<7.1f}")
    print(f"{'4. Text-Length Heuristic':<35} | {metrics_length_prior['v2t_r1']:<8.2f}% | {metrics_length_prior['v2t_r5']:<8.2f}% | {metrics_length_prior['v2t_r10']:<9.2f}% | {metrics_length_prior['v2t_mrr']:<8.4f} | {metrics_length_prior['v2t_median']:<7.1f}")
    print(f"{'5. Original SignCLIP (Mean Pooling)':<35} | {metrics_a['v2t_r1']:<8.2f}% | {metrics_a['v2t_r5']:<8.2f}% | {metrics_a['v2t_r10']:<9.2f}% | {metrics_a['v2t_mrr']:<8.4f} | {metrics_a['v2t_median']:<7.1f}")
    print(f"{'6. SignCLIP (Temporal Query Attn)':<35} | {metrics_b['v2t_r1']:<8.2f}% | {metrics_b['v2t_r5']:<8.2f}% | {metrics_b['v2t_r10']:<9.2f}% | {metrics_b['v2t_mrr']:<8.4f} | {metrics_b['v2t_median']:<7.1f}")

    # 6. Detailed Temporal Sensitivity Comparison (Model A vs Model B)
    pos_a = np.diag(sim_a)
    shuf_a = np.diag(sim_a_shuf)
    rev_a = np.diag(sim_a_rev)
    zero_a = np.diag(sim_a_zero)
    sub_a = np.array([sim_a[(i + 7) % N, i] for i in range(N)])

    pos_b = np.diag(sim_b)
    shuf_b = np.diag(sim_b_shuf)
    rev_b = np.diag(sim_b_rev)
    zero_b = np.diag(sim_b_zero)
    sub_b = np.array([sim_b[(i + 7) % N, i] for i in range(N)])

    sens_report = {
        "model_a_mean_pooling": {
            "matched_pos_sim": float(pos_a.mean()),
            "shuffled_sim": float(shuf_a.mean()),
            "reversed_sim": float(rev_a.mean()),
            "zeroed_sim": float(zero_a.mean()),
            "substituted_sim": float(sub_a.mean()),
            "win_over_shuffled": float(np.mean(pos_a > shuf_a) * 100.0),
            "win_over_reversed": float(np.mean(pos_a > rev_a) * 100.0),
            "win_over_substituted": float(np.mean(pos_a > sub_a) * 100.0),
            "win_over_zeroed": float(np.mean(pos_a > zero_a) * 100.0),
        },
        "model_b_temporal_attention": {
            "matched_pos_sim": float(pos_b.mean()),
            "shuffled_sim": float(shuf_b.mean()),
            "reversed_sim": float(rev_b.mean()),
            "zeroed_sim": float(zero_b.mean()),
            "substituted_sim": float(sub_b.mean()),
            "win_over_shuffled": float(np.mean(pos_b > shuf_b) * 100.0),
            "win_over_reversed": float(np.mean(pos_b > rev_b) * 100.0),
            "win_over_substituted": float(np.mean(pos_b > sub_b) * 100.0),
            "win_over_zeroed": float(np.mean(pos_b > zero_b) * 100.0),
        }
    }

    print(f"\n[3/4] Temporal Sensitivity & Perturbation Comparison:")
    print(f"{'Metric':<35} | {'Model A (Mean Pooling)':<22} | {'Model B (Temporal Attn)':<22}")
    print("-" * 85)
    print(f"{'Matched Pos Cosine Sim':<35} | {pos_a.mean():<22.4f} | {pos_b.mean():<22.4f}")
    print(f"{'Shuffled Frame Cosine Sim':<35} | {shuf_a.mean():<22.4f} | {shuf_b.mean():<22.4f}")
    print(f"{'Reversed Frame Cosine Sim':<35} | {rev_a.mean():<22.4f} | {rev_b.mean():<22.4f}")
    print(f"{'Substituted Video Cosine Sim':<35} | {sub_a.mean():<22.4f} | {sub_b.mean():<22.4f}")
    print(f"{'Zeroed Pose Cosine Sim':<35} | {zero_a.mean():<22.4f} | {zero_b.mean():<22.4f}")
    print(f"{'Win Rate over Shuffled Frames':<35} | {sens_report['model_a_mean_pooling']['win_over_shuffled']:<21.1f}% | {sens_report['model_b_temporal_attention']['win_over_shuffled']:<21.1f}%")
    print(f"{'Win Rate over Reversed Frames':<35} | {sens_report['model_a_mean_pooling']['win_over_reversed']:<21.1f}% | {sens_report['model_b_temporal_attention']['win_over_reversed']:<21.1f}%")
    print(f"{'Win Rate over Substituted Video':<35} | {sens_report['model_a_mean_pooling']['win_over_substituted']:<21.1f}% | {sens_report['model_b_temporal_attention']['win_over_substituted']:<21.1f}%")
    print(f"{'Win Rate over Zeroed Pose':<35} | {sens_report['model_a_mean_pooling']['win_over_zeroed']:<21.1f}% | {sens_report['model_b_temporal_attention']['win_over_zeroed']:<21.1f}%")

    # 7. Source Video Co-Broadcast Caption Analysis
    # Measure caption semantic similarity within same broadcast vs across broadcasts
    text_sim_mat = torch.mm(T_all, T_all.t()).numpy()
    intra_video_sims = []
    inter_video_sims = []
    for i in range(N):
        for j in range(i + 1, N):
            sim = text_sim_mat[i, j]
            if all_vrefs[i] == all_vrefs[j]:
                intra_video_sims.append(sim)
            else:
                inter_video_sims.append(sim)

    broadcast_analysis = {
        "intra_video_mean_sim": float(np.mean(intra_video_sims)) if intra_video_sims else 0.0,
        "inter_video_mean_sim": float(np.mean(inter_video_sims)) if inter_video_sims else 0.0,
        "intra_video_count": len(intra_video_sims),
        "inter_video_count": len(inter_video_sims),
    }
    print(f"\nBroadcast Semantic Overlap Analysis:")
    print(f"Intra-Video Mean Caption Similarity : {broadcast_analysis['intra_video_mean_sim']:.4f} (N={len(intra_video_sims)} pairs)")
    print(f"Inter-Video Mean Caption Similarity : {broadcast_analysis['inter_video_mean_sim']:.4f} (N={len(inter_video_sims)} pairs)")

    # 8. Extract 25 Qualitative Examples
    print("\n[4/4] Gathering 25 Diverse Qualitative Retrieval Examples...")
    qualitative_examples = []
    step = N // 25
    sample_indices = [i * step for i in range(25)]

    for idx in sample_indices:
        scores_b = sim_b[idx]
        scores_a = sim_a[idx]
        top5_indices_b = np.argsort(-scores_b)[:5]
        rank_b = int(np.where(np.argsort(-scores_b) == idx)[0][0]) + 1
        rank_a = int(np.where(np.argsort(-scores_a) == idx)[0][0]) + 1

        candidates_b = []
        for r_pos, c_idx in enumerate(top5_indices_b, 1):
            candidates_b.append({
                "rank": r_pos,
                "text": all_texts[c_idx],
                "cosine_similarity": float(scores_b[c_idx]),
                "is_true_match": bool(c_idx == idx),
            })

        # Check semantic relevance: True if rank <= 10 or text similarity with true caption > 0.60
        top_text_sim = float(text_sim_mat[idx, top5_indices_b[0]])
        is_relevant = bool(rank_b <= 10 or top_text_sim > 0.60)

        qualitative_examples.append({
            "sample_id": all_ids[idx],
            "video_ref": all_vrefs[idx],
            "ground_truth_sentence": all_texts[idx],
            "top_retrieved_sentence": all_texts[top5_indices_b[0]],
            "model_b_rank": rank_b,
            "model_a_rank": rank_a,
            "model_b_pos_similarity": float(pos_b[idx]),
            "model_a_pos_similarity": float(pos_a[idx]),
            "top1_semantic_similarity_to_ground_truth": top_text_sim,
            "is_semantically_relevant": is_relevant,
            "top5_candidates": candidates_b,
        })

    # Save full report
    report = {
        "metadata": {
            "model_a_checkpoint": str(ckpt_a_path),
            "model_a_architecture": "SignCLIP (Global Mean Pooling)",
            "model_b_checkpoint": str(ckpt_b_path),
            "model_b_architecture": "SignCLIP (Learned Temporal Query Cross-Attention, 4 queries)",
            "text_encoder": "sentence-transformers/all-MiniLM-L6-v2 (frozen 384-D)",
            "test_samples": N,
            "source_videos": len(set(all_vrefs)),
        },
        "benchmark_comparison": {
            "random_retrieval": {k: v for k, v in metrics_random.items() if k != "ranks_v2t"},
            "zero_pose_baseline": {k: v for k, v in metrics_zero_b.items() if k != "ranks_v2t"},
            "shuffled_video_baseline": {k: v for k, v in metrics_shuf_b.items() if k != "ranks_v2t"},
            "text_length_heuristic": {k: v for k, v in metrics_length_prior.items() if k != "ranks_v2t"},
            "model_a_original_sign_clip": {k: v for k, v in metrics_a.items() if k != "ranks_v2t"},
            "model_b_temporal_attention_sign_clip": {k: v for k, v in metrics_b.items() if k != "ranks_v2t"},
        },
        "temporal_sensitivity_comparison": sens_report,
        "broadcast_co_occurrence_analysis": broadcast_analysis,
        "qualitative_examples_25": qualitative_examples,
    }

    out_path = project_root / "logs" / "p10_temporal_alignment_report.json"
    out_path.write_text(json.dumps(convert_floats(report), indent=2), encoding="utf-8")
    print(f"\nSaved complete P10 temporal alignment report to: {out_path}")
    return report


if __name__ == "__main__":
    evaluate_p10()
