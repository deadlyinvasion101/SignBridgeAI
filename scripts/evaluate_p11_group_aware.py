"""SignBridge AI — P11: Dual Evaluation Protocol & Broadcast-Aware Contrastive Evaluation.

Evaluates 7 Systems on the held-out test split (513 samples):
1. Random Baseline
2. Zero-Pose Baseline
3. Shuffled-Video Baseline
4. Text-Length Heuristic Baseline
5. Model A: SignCLIP (Mean Pooling, Hard InfoNCE)
6. Model B: SignCLIP (Temporal Query Attention, Hard InfoNCE)
7. Model C: SignCLIP (Temporal Query Attention, Group-Aware Contrastive Learning)

Dual Evaluation Protocol:
- Exact-Match Retrieval: V2T & T2V Recall@1, Recall@5, Recall@10, MRR, Median Rank.
- Semantic Retrieval: Top-1 Semantic Relevance, Top-5 Semantic Relevance,
  Top-1 Avg Semantic Similarity, Top-5 Max Semantic Similarity,
  Top-1 Co-Broadcast Match Rate, Top-5 Co-Broadcast Match Rate.

Also extracts 30 qualitative held-out examples with broadcast attribution and semantic scoring.
"""

import json
from pathlib import Path
import re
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


def compute_dual_metrics(
    sim_mat: np.ndarray,
    text_embs: torch.Tensor,
    video_refs: list,
    texts: list,
) -> dict:
    """Compute both exact-match retrieval metrics and semantic retrieval metrics."""
    N = sim_mat.shape[0]

    # Precompute ground-truth pairwise text semantic similarity [N, N]
    text_sim_mat = torch.mm(text_embs, text_embs.t()).numpy()

    # 1. Exact-Match Retrieval
    v2t_ranks = []
    top1_indices = []
    top5_indices = []

    for i in range(N):
        sorted_indices = np.argsort(-sim_mat[i])
        r = int(np.where(sorted_indices == i)[0][0]) + 1
        v2t_ranks.append(r)
        top1_indices.append(int(sorted_indices[0]))
        top5_indices.append([int(idx) for idx in sorted_indices[:5]])

    v2t_ranks = np.array(v2t_ranks)

    # T2V exact ranks
    t2v_ranks = []
    for j in range(N):
        r = int(np.where(np.argsort(-sim_mat[:, j]) == j)[0][0]) + 1
        t2v_ranks.append(r)
    t2v_ranks = np.array(t2v_ranks)

    # 2. Semantic Retrieval Metrics
    top1_sem_relevance = []
    top5_sem_relevance = []
    top1_sims = []
    top5_max_sims = []
    top1_cobroadcast = []
    top5_cobroadcast = []

    for i in range(N):
        j1 = top1_indices[i]
        top5_j = top5_indices[i]

        # Top-1 metrics
        sim_top1 = float(text_sim_mat[i, j1])
        top1_sims.append(sim_top1)
        is_same_bc_top1 = (video_refs[i] == video_refs[j1])
        top1_cobroadcast.append(is_same_bc_top1)

        # Relevant if exact match, high text sim (>= 0.50), or co-broadcast with sim >= 0.40
        is_rel_top1 = (j1 == i) or (sim_top1 >= 0.50) or (is_same_bc_top1 and sim_top1 >= 0.40)
        top1_sem_relevance.append(is_rel_top1)

        # Top-5 metrics
        sims_top5 = [float(text_sim_mat[i, k]) for k in top5_j]
        top5_max_sims.append(max(sims_top5))

        has_same_bc_top5 = any(video_refs[i] == video_refs[k] for k in top5_j)
        top5_cobroadcast.append(has_same_bc_top5)

        is_rel_top5 = any(
            (k == i) or (float(text_sim_mat[i, k]) >= 0.50) or ((video_refs[i] == video_refs[k]) and float(text_sim_mat[i, k]) >= 0.40)
            for k in top5_j
        )
        top5_sem_relevance.append(is_rel_top5)

    return {
        # Exact-Match Metrics
        "exact_v2t_r1": float(np.mean(v2t_ranks <= 1) * 100.0),
        "exact_v2t_r5": float(np.mean(v2t_ranks <= 5) * 100.0),
        "exact_v2t_r10": float(np.mean(v2t_ranks <= 10) * 100.0),
        "exact_v2t_mrr": float(np.mean(1.0 / v2t_ranks)),
        "exact_v2t_median": float(np.median(v2t_ranks)),
        "exact_t2v_r1": float(np.mean(t2v_ranks <= 1) * 100.0),
        "exact_t2v_r5": float(np.mean(t2v_ranks <= 5) * 100.0),
        "exact_t2v_r10": float(np.mean(t2v_ranks <= 10) * 100.0),
        "exact_t2v_mrr": float(np.mean(1.0 / t2v_ranks)),
        "exact_t2v_median": float(np.median(t2v_ranks)),

        # Semantic Retrieval Metrics
        "semantic_top1_relevance_pct": float(np.mean(top1_sem_relevance) * 100.0),
        "semantic_top5_relevance_pct": float(np.mean(top5_sem_relevance) * 100.0),
        "semantic_top1_mean_sim": float(np.mean(top1_sims)),
        "semantic_top5_mean_max_sim": float(np.mean(top5_max_sims)),
        "cobroadcast_top1_match_pct": float(np.mean(top1_cobroadcast) * 100.0),
        "cobroadcast_top5_match_pct": float(np.mean(top5_cobroadcast) * 100.0),

        # Raw rankings for qualitative indexing
        "ranks_v2t": v2t_ranks,
        "top1_indices": top1_indices,
        "top5_indices": top5_indices,
        "top1_sims": top1_sims,
    }


def run_evaluation():
    config = SignCLIPConfig()
    device = torch.device(config.device)
    print("=== SIGNBRIDGE AI — P11 DUAL EVALUATION PROTOCOL ===")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Load Test Dataset
    test_dataset = SignCLIPDataset(config, split="test", cache_features=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_sign_clip)
    N = len(test_dataset)
    print(f"Test samples: {N} across {len(set(s['video_ref'] for s in test_dataset.samples))} source broadcast videos.")

    # 1. Load Model A (Mean Pooling, Hard InfoNCE)
    ckpt_a_path = config.checkpoint_dir / "sign_clip_best.pt"
    assert ckpt_a_path.exists(), f"Model A missing: {ckpt_a_path}"
    cfg_a = SignCLIPConfig(pooling_type="mean", loss_type="hard_infonce")
    model_a = SignCLIPModel(cfg_a)
    ckpt_a = torch.load(ckpt_a_path, map_location="cpu", weights_only=False)
    model_a.load_state_dict(ckpt_a["model_state_dict"])
    model_a.to(device)
    model_a.eval()
    print(f"Loaded Model A (Mean Pooling, Dev MRR={ckpt_a.get('val_metrics', {}).get('dev_v2t_mrr', 'N/A')})")

    # 2. Load Model B (Temporal Query Attention, Hard InfoNCE)
    ckpt_b_path = config.checkpoint_dir / "sign_clip_temporal_attn_best.pt"
    assert ckpt_b_path.exists(), f"Model B missing: {ckpt_b_path}"
    cfg_b = SignCLIPConfig(pooling_type="temporal_attention", loss_type="hard_infonce")
    model_b = SignCLIPModel(cfg_b)
    ckpt_b = torch.load(ckpt_b_path, map_location="cpu", weights_only=False)
    model_b.load_state_dict(ckpt_b["model_state_dict"])
    model_b.to(device)
    model_b.eval()
    print(f"Loaded Model B (Temporal Attention, Dev MRR={ckpt_b.get('val_metrics', {}).get('dev_v2t_mrr', 'N/A')})")

    # 3. Load Model C (Temporal Query Attention, Group-Aware Contrastive)
    ckpt_c_path = config.checkpoint_dir / "sign_clip_group_aware_best.pt"
    assert ckpt_c_path.exists(), f"Model C missing: {ckpt_c_path}"
    cfg_c = SignCLIPConfig(pooling_type="temporal_attention", loss_type="group_aware")
    model_c = SignCLIPModel(cfg_c)
    ckpt_c = torch.load(ckpt_c_path, map_location="cpu", weights_only=False)
    model_c.load_state_dict(ckpt_c["model_state_dict"])
    model_c.to(device)
    model_c.eval()
    print(f"Loaded Model C (Group-Aware, Dev MRR={ckpt_c.get('val_metrics', {}).get('dev_v2t_mrr', 'N/A')})")

    # 4. Extract Representations for All 3 Models & Perturbations
    print("\n[1/3] Extracting visual representations and perturbations...")
    v_a_list, v_b_list, v_c_list = [], [], []
    v_c_shuf_list, v_c_zero_list = [], []
    t_embs_list = []
    all_texts, all_ids, all_vrefs = [], [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Encoding test split"):
            feats = batch["features"].to(device)
            mask = batch["feature_mask"].to(device)
            t_batch = batch["text_embeddings"].to(device)
            B, T, D = feats.shape

            # Standard encodings
            v_a = model_a.encode_video(feats, mask=mask)
            v_b = model_b.encode_video(feats, mask=mask)
            v_c = model_c.encode_video(feats, mask=mask)

            v_a_list.append(v_a.cpu())
            v_b_list.append(v_b.cpu())
            v_c_list.append(v_c.cpu())
            t_embs_list.append(t_batch.cpu())
            all_texts.extend(batch["texts"])
            all_ids.extend(batch["ids"])
            all_vrefs.extend(batch["video_refs"])

            # Model C Shuffled
            f_shuf = feats.clone()
            for b in range(B):
                v_len = int(mask[b].sum().item())
                if v_len > 1:
                    perm = torch.randperm(v_len)
                    f_shuf[b, :v_len] = feats[b, :v_len][perm]
            v_c_shuf = model_c.encode_video(f_shuf, mask=mask)
            v_c_shuf_list.append(v_c_shuf.cpu())

            # Model C Zero-Pose
            f_zero = torch.zeros_like(feats)
            v_c_zero = model_c.encode_video(f_zero, mask=mask)
            v_c_zero_list.append(v_c_zero.cpu())

    T_all = torch.cat(t_embs_list, dim=0)    # [N, 384]
    VA = torch.cat(v_a_list, dim=0)          # [N, 384]
    VB = torch.cat(v_b_list, dim=0)          # [N, 384]
    VC = torch.cat(v_c_list, dim=0)          # [N, 384]
    VC_shuf = torch.cat(v_c_shuf_list, dim=0)# [N, 384]
    VC_zero = torch.cat(v_c_zero_list, dim=0)# [N, 384]

    # Compute Similarity Matrices [N, N]
    sim_a = torch.mm(VA, T_all.t()).numpy()
    sim_b = torch.mm(VB, T_all.t()).numpy()
    sim_c = torch.mm(VC, T_all.t()).numpy()
    sim_c_shuf = torch.mm(VC_shuf, T_all.t()).numpy()
    sim_c_zero = torch.mm(VC_zero, T_all.t()).numpy()

    # System 1: Random Baseline
    np.random.seed(42)
    sim_random = np.random.randn(N, N)

    # System 4: Text-Length Heuristic Baseline
    lengths = np.array([len(t.split()) for t in all_texts])
    sim_length = -np.abs(lengths[:, None] - lengths[None, :]).astype(float)

    # 5. Compute Dual Metrics for All 7 Systems
    print("\n[2/3] Evaluating All 7 Systems on Dual Evaluation Protocol...")
    systems = {
        "1_Random_Baseline": compute_dual_metrics(sim_random, T_all, all_vrefs, all_texts),
        "2_Zero_Pose_Baseline": compute_dual_metrics(sim_c_zero, T_all, all_vrefs, all_texts),
        "3_Shuffled_Video_Baseline": compute_dual_metrics(sim_c_shuf, T_all, all_vrefs, all_texts),
        "4_Text_Length_Heuristic": compute_dual_metrics(sim_length, T_all, all_vrefs, all_texts),
        "5_Model_A_Mean_Pooling": compute_dual_metrics(sim_a, T_all, all_vrefs, all_texts),
        "6_Model_B_Temporal_Attention": compute_dual_metrics(sim_b, T_all, all_vrefs, all_texts),
        "7_Model_C_Group_Aware": compute_dual_metrics(sim_c, T_all, all_vrefs, all_texts),
    }

    print("\n" + "="*85)
    print(f"{'System':<30} | {'Exact R@1':<10} | {'Exact R@10':<11} | {'Exact MRR':<10} | {'Sem Top1%':<10} | {'Sem Top5%':<10} | {'CoBC Top1%':<10}")
    print("="*85)
    for name, m in systems.items():
        print(
            f"{name:<30} | "
            f"{m['exact_v2t_r1']:>8.2f}% | "
            f"{m['exact_v2t_r10']:>9.2f}% | "
            f"{m['exact_v2t_mrr']:>10.4f} | "
            f"{m['semantic_top1_relevance_pct']:>9.1f}% | "
            f"{m['semantic_top5_relevance_pct']:>9.1f}% | "
            f"{m['cobroadcast_top1_match_pct']:>9.1f}%"
        )
    print("="*85)

    # 6. Extract 30 Qualitative Held-Out Examples for Model C
    print("\n[3/3] Compiling 30 Qualitative Held-Out Test Samples for Model C...")
    m_c = systems["7_Model_C_Group_Aware"]
    qualitative_samples = []

    # Select 30 diverse indices spread across test split
    step = N // 30
    selected_indices = [i * step for i in range(30)]

    for idx in selected_indices:
        s_id = all_ids[idx]
        v_ref = all_vrefs[idx]
        true_ref = all_texts[idx]

        j1 = m_c["top1_indices"][idx]
        retrieved_text = all_texts[j1]
        retrieved_vref = all_vrefs[j1]

        exact_match = (j1 == idx)
        bc_match = (v_ref == retrieved_vref)
        text_sim = float(m_c["top1_sims"][idx])
        rank = int(m_c["ranks_v2t"][idx])

        # Relevance rating
        if exact_match:
            relevance = "Exact Match"
        elif text_sim >= 0.50:
            relevance = "Relevant"
        elif text_sim >= 0.35 or (bc_match and text_sim >= 0.30):
            relevance = "Partially Relevant"
        else:
            relevance = "Irrelevant"

        qualitative_samples.append({
            "sample_index": idx,
            "sample_id": s_id,
            "source_video_ref": v_ref,
            "true_reference": true_ref,
            "model_c_top1_retrieved": retrieved_text,
            "retrieved_video_ref": retrieved_vref,
            "exact_match": exact_match,
            "broadcast_match": bc_match,
            "semantic_text_cosine": round(text_sim, 4),
            "exact_rank": rank,
            "semantic_relevance": relevance,
        })

    # Prepare final payload (omitting large raw rank arrays)
    clean_systems = {}
    for name, m in systems.items():
        clean_systems[name] = {k: v for k, v in m.items() if not k.startswith("ranks") and not k.startswith("top")}

    output_payload = {
        "evaluation_summary": clean_systems,
        "qualitative_samples_30": qualitative_samples,
    }

    out_file = project_root / "logs" / "p11_dual_evaluation_report.json"
    out_file.write_text(json.dumps(convert_floats(output_payload), indent=2), encoding="utf-8")
    print(f"\nSaved P11 Dual Evaluation Report to: {out_file}")
    return output_payload


if __name__ == "__main__":
    run_evaluation()
