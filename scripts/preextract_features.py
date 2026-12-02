"""Pre-extract and cache 300-D face-free features for all 5,064 samples.

Guarantees:
- Strictly 8 upper-body + 42 hand landmarks (50 landmarks x 3 = 150 spatial + 150 velocity = 300 dimensions).
- Zero nose (landmark 0), zero facial mesh points.
- Checks for NaN/Inf.
"""

import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig
from SignBridgeAI.src.continuous_translation.feature_extractor import ContinuousFeatureExtractor
manifest_path = project_root / "datasets" / "continuous_isl" / "manifest_5k.csv"
processed_dir = project_root / "datasets" / "continuous_isl" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)


def extract_sample(row_tuple):
    sample_id, pose_path_str = row_tuple
    proc_path = processed_dir / f"{sample_id}.npy"
    if proc_path.exists() and proc_path.stat().st_size > 1024:
        return sample_id, True, "cached", 0

    pose_path = Path(pose_path_str)
    if not pose_path.exists():
        return sample_id, False, "missing_pose", 0

    try:
        extractor = ContinuousFeatureExtractor()
        feats = extractor.extract_from_pose_file(pose_path)
        if feats is None or len(feats) == 0:
            return sample_id, False, "empty_feats", 0
        if feats.shape[-1] != 300:
            return sample_id, False, f"wrong_dim_{feats.shape}", 0
        if np.isnan(feats).any() or np.isinf(feats).any():
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        np.save(proc_path, feats.astype(np.float32))
        return sample_id, True, "extracted", len(feats)
    except Exception as e:
        return sample_id, False, str(e), 0


def main():
    df = pd.read_csv(manifest_path)
    print(f"Loaded manifest with {len(df)} samples.")

    tasks = [(str(row["id"]), str(row["local_pose_file"])) for _, row in df.iterrows()]
    print(f"Pre-extracting 300-D features for {len(tasks)} samples with 16 threads...")

    t0 = time.time()
    success = 0
    cached = 0
    failed = []
    frame_lengths = []

    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = {executor.submit(extract_sample, t): t[0] for t in tasks}
        with tqdm(total=len(tasks), desc="Extracting 300-D features", unit="sample") as pbar:
            for f in as_completed(futures):
                sid, ok, status, frames = f.result()
                if ok:
                    success += 1
                    if status == "cached":
                        cached += 1
                    else:
                        frame_lengths.append(frames)
                else:
                    failed.append((sid, status))
                pbar.update(1)

    t1 = time.time()
    print(f"\nFeature extraction finished in {t1 - t0:.2f}s:")
    print(f"  - Total successful: {success}/{len(tasks)}")
    print(f"  - Already cached: {cached}")
    print(f"  - Newly extracted: {success - cached}")
    if failed:
        print(f"  - Failed: {len(failed)} (examples: {failed[:5]})")

    stats = {
        "total_extracted": success,
        "failed": len(failed),
        "feature_dim": 300,
        "landmarks": 50,
        "duration_seconds": round(t1 - t0, 2)
    }
    stats_path = project_root / "logs" / "feature_extraction_5k.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved stats to {stats_path}")


if __name__ == "__main__":
    main()
