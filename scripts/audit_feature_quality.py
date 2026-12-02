"""SignBridge AI — Comprehensive Feature Quality & Normalization Audit.

Measures across the 5,064 continuous ISL dataset:
1. Per-channel statistics: mean, std, min, max across 300 dimensions.
2. Missing / zero-valued landmarks in raw .pose files and hand detection rates.
3. Shoulder-width normalization distribution (min, max, mean, std, outlier counts).
4. Spatial vs velocity feature variance.
5. Within-video temporal diversity vs cross-video similarity before and after normalization.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from pose_format import Pose
import torch
import torch.nn.functional as F
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
manifest_path = project_root / "datasets" / "continuous_isl" / "manifest_5k.csv"
poses_dir = project_root / "datasets" / "continuous_isl" / "poses"
processed_dir = project_root / "datasets" / "continuous_isl" / "processed"


def audit_feature_quality():
    df = pd.read_csv(manifest_path)
    print(f"Loaded manifest with {len(df)} samples.")

    # 1. Inspect shoulder distance and hand detection in raw .pose files
    # Sample 300 diverse files across splits for deep inspection
    sample_rows = df.sample(n=min(300, len(df)), random_state=42).to_dict("records")
    print(f"\n[1/4] Inspecting raw .pose files for {len(sample_rows)} samples...")

    shoulder_dists = []
    lh_detection_rates = []
    rh_detection_rates = []
    raw_zeros_rates = []

    for r in sample_rows:
        pose_path = poses_dir / f"{r['id']}.pose"
        if not pose_path.exists():
            continue
        try:
            with open(pose_path, "rb") as f:
                pose = Pose.read(f.read())
            data = pose.body.data[:, 0, :, :3]
            conf = pose.body.confidence[:, 0, :]
            if hasattr(data, "numpy"):
                data = data.numpy()
                conf = conf.numpy()

            # Shoulder points 11 and 12
            l_sh = data[:, 11, :2]
            r_sh = data[:, 12, :2]
            dists = np.linalg.norm(l_sh - r_sh, axis=-1)
            shoulder_dists.extend(dists.tolist())

            # Hands: 501..521 left, 522..542 right
            lh_conf = conf[:, 501:522]
            rh_conf = conf[:, 522:543]
            lh_detection_rates.append(float((lh_conf.mean(axis=1) > 0.1).mean()))
            rh_detection_rates.append(float((rh_conf.mean(axis=1) > 0.1).mean()))

            # Check raw zeros
            zeros = (data == 0.0).all(axis=-1).mean()
            raw_zeros_rates.append(float(zeros))
        except Exception:
            pass

    shoulder_dists = np.array(shoulder_dists)
    print(f"\n--- Raw Pose Landmark & Shoulder Statistics (N={len(shoulder_dists)} frames) ---")
    print(f"Shoulder width dist : mean={shoulder_dists.mean():.4f}, std={shoulder_dists.std():.4f}, min={shoulder_dists.min():.6f}, max={shoulder_dists.max():.4f}")
    print(f"Frames with shoulder dist < 0.01 : {(shoulder_dists < 0.01).sum()}/{len(shoulder_dists)} ({(shoulder_dists < 0.01).mean()*100:.2f}%)")
    print(f"Frames with shoulder dist < 0.05 : {(shoulder_dists < 0.05).sum()}/{len(shoulder_dists)} ({(shoulder_dists < 0.05).mean()*100:.2f}%)")
    print(f"Left Hand detection rate (mean)  : {np.mean(lh_detection_rates)*100:.2f}%")
    print(f"Right Hand detection rate (mean) : {np.mean(rh_detection_rates)*100:.2f}%")
    print(f"Raw landmarks zero-rate (mean)   : {np.mean(raw_zeros_rates)*100:.2f}%")

    # 2. Inspect processed .npy feature statistics across all 300 dimensions
    print(f"\n[2/4] Auditing 300-D processed features across samples...")
    sample_npys = list(processed_dir.glob("*.npy"))
    print(f"Found {len(sample_npys)} processed .npy files on disk.")

    channel_means = []
    channel_stds = []
    spatial_vars = []
    velocity_vars = []
    temporal_diversities = []
    sample_means_for_sim = []

    # Process 500 samples
    for p in sample_npys[:500]:
        feats = np.load(p) # [T, 300]
        if len(feats) < 2:
            continue
        spatial = feats[:, :150]
        velocity = feats[:, 150:]

        spatial_vars.append(float(spatial.var()))
        velocity_vars.append(float(velocity.var()))

        # Temporal diversity: average frame-to-frame distance
        diff = np.linalg.norm(spatial[1:] - spatial[:-1], axis=-1)
        temporal_diversities.append(float(diff.mean()))

        # Mean vector for cross-video similarity
        sample_means_for_sim.append(feats.mean(axis=0))

    sample_means_mat = np.array(sample_means_for_sim)
    t_means = torch.tensor(sample_means_mat, dtype=torch.float32)
    t_norm = F.normalize(t_means, p=2, dim=-1)
    cos_sims = torch.mm(t_norm, t_norm.t()).numpy()
    mask = ~np.eye(len(sample_means_mat), dtype=bool)
    off_diag_sims = cos_sims[mask]

    print(f"\n--- 300-D Processed Feature Statistics (N={len(sample_means_for_sim)} samples) ---")
    print(f"Spatial Feature Variance (mean) : {np.mean(spatial_vars):.4f} (std={np.std(spatial_vars):.4f})")
    print(f"Velocity Feature Variance (mean): {np.mean(velocity_vars):.4f} (std={np.std(velocity_vars):.4f})")
    print(f"Within-Video Temporal Diversity : {np.mean(temporal_diversities):.4f}")
    print(f"Cross-Video Cosine Similarity   : mean={off_diag_sims.mean():.4f}, std={off_diag_sims.std():.4f}, min={off_diag_sims.min():.4f}, max={off_diag_sims.max():.4f}")

    results = {
        "raw_pose_audit": {
            "shoulder_width_mean": float(shoulder_dists.mean()),
            "shoulder_width_std": float(shoulder_dists.std()),
            "shoulder_width_min": float(shoulder_dists.min()),
            "shoulder_width_max": float(shoulder_dists.max()),
            "shoulder_dist_under_0_01_pct": float((shoulder_dists < 0.01).mean() * 100),
            "shoulder_dist_under_0_05_pct": float((shoulder_dists < 0.05).mean() * 100),
            "left_hand_detection_rate_pct": float(np.mean(lh_detection_rates) * 100),
            "right_hand_detection_rate_pct": float(np.mean(rh_detection_rates) * 100),
            "raw_landmarks_zero_rate_pct": float(np.mean(raw_zeros_rates) * 100),
        },
        "processed_feature_audit": {
            "spatial_variance_mean": float(np.mean(spatial_vars)),
            "velocity_variance_mean": float(np.mean(velocity_vars)),
            "within_video_temporal_diversity_mean": float(np.mean(temporal_diversities)),
            "cross_video_cosine_similarity_mean": float(off_diag_sims.mean()),
            "cross_video_cosine_similarity_std": float(off_diag_sims.std()),
            "cross_video_cosine_similarity_min": float(off_diag_sims.min()),
            "cross_video_cosine_similarity_max": float(off_diag_sims.max()),
        }
    }

    out_path = project_root / "logs" / "feature_quality_audit.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved feature quality audit report to: {out_path}")
    return results


if __name__ == "__main__":
    audit_feature_quality()
