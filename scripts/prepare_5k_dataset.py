"""SignBridge AI — 5,000-Sample Continuous ISL Dataset Preparation & Downloader.

Expands the continuous ISL dataset to 5,000 paired sequence-to-text samples with
strict source-video grouping, zero cross-split leakage, and maximum video diversity.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
import urllib.request
import urllib.error
from typing import Dict, List, Set, Tuple
import pandas as pd
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
continuous_dir = project_root / "datasets" / "continuous_isl"
poses_dir = continuous_dir / "poses"
annotations_path = project_root / "datasets" / "metadata" / "isltranslate_isign" / "annotations.csv"
pilot_manifest_path = continuous_dir / "manifest_subset.csv"
manifest_5k_path = continuous_dir / "manifest_5k.csv"

poses_dir.mkdir(parents=True, exist_ok=True)


def select_5000_samples() -> pd.DataFrame:
    """Select a high-diversity, source-video-grouped 5,000 sample subset."""
    print("Loading annotations from:", annotations_path)
    df_annot = pd.read_csv(annotations_path)
    df_pilot = pd.read_csv(pilot_manifest_path)

    print(f"Loaded {len(df_annot)} total annotations from benchmark.")
    print(f"Loaded {len(df_pilot)} existing pilot samples.")

    # Track existing videos and IDs
    existing_train_vids = set(df_pilot[df_pilot["split"] == "train"]["video_ref"])
    existing_dev_vids = set(df_pilot[df_pilot["split"] == "dev"]["video_ref"])
    existing_test_vids = set(df_pilot[df_pilot["split"] == "test"]["video_ref"])
    all_assigned_vids: Set[str] = existing_train_vids | existing_dev_vids | existing_test_vids

    target_totals = {
        "train": 4000,
        "dev": 500,
        "test": 500
    }

    selected_dfs = []

    for split in ["train", "dev", "test"]:
        target = target_totals[split]
        # Include existing samples from pilot for this split
        existing_split_df = df_pilot[df_pilot["split"] == split].copy()
        current_count = len(existing_split_df)
        needed = target - current_count

        print(f"\n[{split.upper()}] Existing: {current_count} clips across {existing_split_df['video_ref'].nunique()} videos. Target: {target} (Need {needed} more)")

        # Candidate pool: clips in this split whose video_ref has NOT been assigned to any split
        split_candidates = df_annot[
            (df_annot["split"] == split) & (~df_annot["video_ref"].isin(all_assigned_vids))
        ].copy()

        # Prioritize videos with 5 to 35 clips to maximize source-video diversity
        v_sizes = split_candidates.groupby("video_ref").size()
        valid_vids = v_sizes[(v_sizes >= 5) & (v_sizes <= 35)].index

        # Deterministic shuffle with seed 42
        shuffled_vids = pd.Series(valid_vids).sample(frac=1.0, random_state=42).tolist()

        chosen_vids = []
        collected = 0
        for v in shuffled_vids:
            c = v_sizes[v]
            chosen_vids.append(v)
            all_assigned_vids.add(v)
            collected += c
            if collected >= needed:
                break

        new_split_df = split_candidates[split_candidates["video_ref"].isin(chosen_vids)].copy()
        combined_split_df = pd.concat([existing_split_df, new_split_df], ignore_index=True)
        selected_dfs.append(combined_split_df)

        print(f"[{split.upper()}] Added {len(chosen_vids)} videos ({len(new_split_df)} clips). New total: {len(combined_split_df)} clips across {combined_split_df['video_ref'].nunique()} unique videos.")

    final_df = pd.concat(selected_dfs, ignore_index=True)

    # Re-verify zero video leakage across splits
    tr_vids = set(final_df[final_df["split"] == "train"]["video_ref"])
    dv_vids = set(final_df[final_df["split"] == "dev"]["video_ref"])
    te_vids = set(final_df[final_df["split"] == "test"]["video_ref"])

    assert len(tr_vids.intersection(dv_vids)) == 0, "Video leakage between train and dev!"
    assert len(tr_vids.intersection(te_vids)) == 0, "Video leakage between train and test!"
    assert len(dv_vids.intersection(te_vids)) == 0, "Video leakage between dev and test!"
    assert len(final_df) == len(final_df["id"].drop_duplicates()), "Duplicate clip IDs detected!"

    print("\n[Verification Passed] Zero source-video overlap across splits!")
    print(f"Total samples: {len(final_df)}")
    print(f"Train: {len(final_df[final_df['split']=='train'])} clips across {len(tr_vids)} videos")
    print(f"Dev:   {len(final_df[final_df['split']=='dev'])} clips across {len(dv_vids)} videos")
    print(f"Test:  {len(final_df[final_df['split']=='test'])} clips across {len(te_vids)} videos")
    print(f"Total unique source videos: {len(tr_vids | dv_vids | te_vids)}")

    return final_df


def download_single_pose(item: Tuple[str, str]) -> Tuple[str, bool, int, str]:
    """Download one .pose file from Hugging Face resolve URL."""
    sample_id, pose_rel_path = item
    local_path = poses_dir / f"{sample_id}.pose"

    if local_path.exists() and local_path.stat().st_size > 1024:
        return sample_id, True, local_path.stat().st_size, "cached"

    url = f"https://huggingface.co/datasets/pedroodb/glosl-isl/resolve/main/{pose_rel_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "SignBridgeAI/2.0"})

    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                content = resp.read()
                if len(content) < 512:
                    raise ValueError(f"Downloaded content too small: {len(content)} bytes")
                local_path.write_bytes(content)
                return sample_id, True, len(content), "downloaded"
        except Exception as e:
            if attempt == 3:
                return sample_id, False, 0, str(e)
            time.sleep(1.0 + attempt * 2.0)

    return sample_id, False, 0, "Max retries exceeded"


def download_5000_dataset(df: pd.DataFrame, max_workers: int = 32) -> pd.DataFrame:
    """Download all selected .pose files concurrently."""
    tasks = [(str(row["id"]), str(row["pose_file"])) for _, row in df.iterrows()]
    print(f"\n[Downloader] Starting concurrent download of {len(tasks)} .pose files with {max_workers} worker threads...")

    success_count = 0
    cached_count = 0
    failed_items = []
    total_bytes = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_id = {executor.submit(download_single_pose, t): t[0] for t in tasks}
        with tqdm(total=len(tasks), desc="Downloading .pose files", unit="file") as pbar:
            for future in as_completed(future_to_id):
                sid, success, n_bytes, status = future.result()
                if success:
                    success_count += 1
                    total_bytes += n_bytes
                    if status == "cached":
                        cached_count += 1
                else:
                    failed_items.append((sid, status))
                pbar.update(1)

    mb_downloaded = total_bytes / (1024 * 1024)
    gb_downloaded = mb_downloaded / 1024
    print(f"\n[Downloader] Completed: {success_count}/{len(tasks)} files verified/downloaded.")
    print(f"  - Already cached locally: {cached_count}")
    print(f"  - Newly downloaded: {success_count - cached_count}")
    print(f"  - Total disk storage: {mb_downloaded:.1f} MB ({gb_downloaded:.2f} GB)")

    if failed_items:
        print(f"  [Warning] {len(failed_items)} downloads failed. Examples: {failed_items[:5]}")
        # Drop failed items from df to guarantee 100% data integrity
        failed_sids = set(f[0] for f in failed_items)
        df = df[~df["id"].astype(str).isin(failed_sids)].copy()
        print(f"  Retained {len(df)} successfully downloaded samples.")

    # Add local path and verify existence
    df["local_pose_file"] = df["id"].apply(lambda sid: str(poses_dir / f"{sid}.pose"))
    df["downloaded"] = df["local_pose_file"].apply(lambda p: Path(p).exists() and Path(p).stat().st_size > 1024)

    # Save to manifest_5k.csv and update manifest_subset.csv
    df.to_csv(manifest_5k_path, index=False)
    print(f"Saved 5,000-sample manifest to: {manifest_5k_path}")

    # Also update manifest_subset.csv so the entire pipeline seamlessly operates on the 5k dataset
    df.to_csv(pilot_manifest_path, index=False)
    print(f"Updated active manifest {pilot_manifest_path} to point to {len(df)} samples.")

    # Save metadata summary
    summary = {
        "total_samples": len(df),
        "total_storage_mb": round(mb_downloaded, 2),
        "total_storage_gb": round(gb_downloaded, 3),
        "split_counts": {s: int(c) for s, c in df["split"].value_counts().items()},
        "split_unique_videos": {
            s: int(df[df["split"] == s]["video_ref"].nunique()) for s in ["train", "dev", "test"]
        },
        "total_unique_videos": int(df["video_ref"].nunique()),
        "manifest_path": str(manifest_5k_path)
    }
    summary_path = project_root / "logs" / "dataset_5k_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved dataset summary to: {summary_path}")

    return df


if __name__ == "__main__":
    t0 = time.time()
    selected_df = select_5000_samples()
    final_df = download_5000_dataset(selected_df, max_workers=32)
    t1 = time.time()
    print(f"\nEntire 5,000 dataset preparation took {t1 - t0:.1f} seconds.")
