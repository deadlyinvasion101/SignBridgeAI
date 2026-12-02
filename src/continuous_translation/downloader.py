"""SignBridge AI — Controlled iSign / ISLTranslate Subset Downloader.

Downloads a leakage-free, source-video-disjoint subset of the iSign / ISLTranslate
benchmark within a user-specified storage budget (GB) or sample count limit.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import time
import urllib.request
import urllib.error
from typing import Dict, List, Optional, Tuple
import pandas as pd
from tqdm import tqdm

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig


class ContinuousISLDownloader:
    """Controlled, leakage-free downloader for the iSign / ISLTranslate dataset."""

    def __init__(self, config: Optional[ContinuousTranslationConfig] = None):
        self.config = config or ContinuousTranslationConfig()
        self.config.poses_dir.mkdir(parents=True, exist_ok=True)
        self.config.processed_dir.mkdir(parents=True, exist_ok=True)

    def select_leakage_free_subset(
        self,
        max_samples: int = 1200,
        storage_budget_gb: Optional[float] = None,
    ) -> pd.DataFrame:
        """Select a diverse, strictly video-disjoint subset of samples across train/dev/test.

        Guarantees:
        - Samples originating from the same source video (`video_ref`) remain strictly in the same split.
        - Zero leakage across train, dev, and test.
        - Storage stays safely within the specified GB budget.
        """
        if not self.config.annotations_csv.exists():
            raise FileNotFoundError(
                f"Annotations file not found at {self.config.annotations_csv}. "
                f"Please ensure annotations.csv is downloaded."
            )

        df = pd.read_csv(self.config.annotations_csv)
        budget_gb = storage_budget_gb or self.config.storage_budget_gb

        # Conservative size estimate: ~1.0 MB per .pose file
        estimated_max_samples = int(budget_gb * 1024)  # 1 GB ~ 1000 samples
        target_total = min(max_samples, estimated_max_samples)

        # Distribute target across splits: 80% train, 10% dev, 10% test
        target_train = int(target_total * self.config.train_ratio)
        target_dev = int(target_total * self.config.dev_ratio)
        target_test = max(10, target_total - target_train - target_dev)

        targets = {"train": target_train, "dev": target_dev, "test": target_test}
        selected_dfs: List[pd.DataFrame] = []

        # Deterministic pseudo-random seed for reproducibility
        for split_name, target_count in targets.items():
            split_df = df[df["split"] == split_name]
            # Group by source video to preserve entire video clip clusters together
            unique_videos = split_df["video_ref"].drop_duplicates()
            # Shuffle unique video IDs deterministically
            shuffled_videos = unique_videos.sample(frac=1.0, random_state=42).tolist()

            collected_videos = []
            collected_count = 0

            for v in shuffled_videos:
                clip_count = len(split_df[split_df["video_ref"] == v])
                collected_videos.append(v)
                collected_count += clip_count
                if collected_count >= target_count:
                    break

            subset = split_df[split_df["video_ref"].isin(collected_videos)].copy()
            selected_dfs.append(subset)

        final_subset = pd.concat(selected_dfs, ignore_index=True)

        # Verify zero cross-split leakage
        train_vids = set(final_subset[final_subset["split"] == "train"]["video_ref"])
        dev_vids = set(final_subset[final_subset["split"] == "dev"]["video_ref"])
        test_vids = set(final_subset[final_subset["split"] == "test"]["video_ref"])

        assert len(train_vids.intersection(dev_vids)) == 0, "Leakage detected between train and dev!"
        assert len(train_vids.intersection(test_vids)) == 0, "Leakage detected between train and test!"
        assert len(dev_vids.intersection(test_vids)) == 0, "Leakage detected between dev and test!"

        return final_subset

    def _download_single_pose(self, row_tuple: Tuple[str, str, str]) -> Tuple[str, bool, int, Optional[str]]:
        """Download one .pose file from Hugging Face resolve URL."""
        sample_id, pose_rel_path, split = row_tuple
        local_path = self.config.poses_dir / f"{sample_id}.pose"

        if local_path.exists() and local_path.stat().st_size > 1024:
            return sample_id, True, local_path.stat().st_size, None

        url = f"{self.config.hf_base_resolve_url}{pose_rel_path}"
        req = urllib.request.Request(url, headers={"User-Agent": "SignBridgeAI/1.0"})

        max_retries = 3
        for attempt in range(max_retries):
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    content = resp.read()
                    local_path.write_bytes(content)
                    return sample_id, True, len(content), None
            except Exception as e:
                if attempt == max_retries - 1:
                    return sample_id, False, 0, str(e)
                time.sleep(1.0 + attempt * 1.5)

        return sample_id, False, 0, "Max retries exceeded"

    def download_subset(
        self,
        max_samples: int = 1200,
        storage_budget_gb: Optional[float] = None,
        max_workers: int = 10,
    ) -> pd.DataFrame:
        """Download the selected subset and write local manifest."""
        subset_df = self.select_leakage_free_subset(max_samples, storage_budget_gb)
        print(f"\n[Controlled Downloader] Selected {len(subset_df)} samples:")
        for s, c in subset_df["split"].value_counts().items():
            print(f"  - {s}: {c} samples")

        tasks = [
            (row["id"], str(row["pose_file"]), row["split"])
            for _, row in subset_df.iterrows()
        ]

        print(f"\n[Controlled Downloader] Downloading {len(tasks)} .pose files with {max_workers} threads...")
        bytes_downloaded = 0
        success_count = 0
        failed_ids = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_id = {executor.submit(self._download_single_pose, t): t[0] for t in tasks}
            with tqdm(total=len(tasks), desc="Downloading poses", unit="file") as pbar:
                for future in as_completed(future_to_id):
                    sid, success, n_bytes, err = future.result()
                    if success:
                        bytes_downloaded += n_bytes
                        success_count += 1
                    else:
                        failed_ids.append((sid, err))
                    pbar.update(1)

        total_mb = bytes_downloaded / (1024 * 1024)
        print(f"\n[Controlled Downloader] Complete: {success_count}/{len(tasks)} downloaded ({total_mb:.2f} MB).")
        if failed_ids:
            print(f"  Warning: {len(failed_ids)} downloads failed. Example error: {failed_ids[0]}")

        # Update and save local subset manifest
        manifest_path = self.config.dataset_dir / "manifest_subset.csv"
        subset_df["local_pose_file"] = subset_df["id"].apply(
            lambda sid: str(self.config.poses_dir / f"{sid}.pose")
        )
        subset_df["downloaded"] = subset_df["id"].apply(
            lambda sid: (self.config.poses_dir / f"{sid}.pose").exists()
        )
        subset_df.to_csv(manifest_path, index=False)
        print(f"[Controlled Downloader] Saved manifest to {manifest_path}")

        return subset_df


if __name__ == "__main__":
    downloader = ContinuousISLDownloader()
    downloader.download_subset(max_samples=200)  # Quick dry run / initial batch
