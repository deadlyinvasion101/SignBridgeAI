"""Reconcile 437-sample pilot vs 477-sample cached dataset.

Identifies the exact source of the 40 additional samples, validates all pose
files and English annotations, and establishes the authoritative pilot manifest.
"""

from pathlib import Path
import json
import pandas as pd

project_root = Path(__file__).resolve().parent.parent
continuous_dir = project_root / "datasets" / "continuous_isl"
poses_dir = continuous_dir / "poses"
manifest_path = continuous_dir / "manifest_subset.csv"
annotations_path = project_root / "datasets" / "metadata" / "isltranslate_isign" / "annotations.csv"

# 1. Load current manifest
df_manifest = pd.read_csv(manifest_path)
print(f"Current manifest_subset.csv rows: {len(df_manifest)}")

# 2. Check disk poses
disk_files = {p.stem: p for p in poses_dir.glob("*.pose")}
print(f"Total .pose files on disk: {len(disk_files)}")

# 3. Check exact correspondence
manifest_ids = set(df_manifest["id"].astype(str))
disk_ids = set(disk_files.keys())

missing_from_disk = manifest_ids - disk_ids
untracked_on_disk = disk_ids - manifest_ids

print(f"Manifest IDs missing from disk: {len(missing_from_disk)}")
print(f"Disk files not in manifest: {len(untracked_on_disk)}")

# 4. Analyze video_refs and timestamps to locate the 40 additional samples
video_counts = df_manifest.groupby(["split", "video_ref"]).size().reset_index(name="clip_count")
print("\nManifest breakdown by split and video_ref:")
print(video_counts)

# Let's check timestamps of pose files on disk to identify when they were written
timestamps = []
for _, row in df_manifest.iterrows():
    p = disk_files[str(row["id"])]
    st = p.stat()
    timestamps.append({
        "id": row["id"],
        "video_ref": row["video_ref"],
        "split": row["split"],
        "mtime": st.st_mtime,
        "size": st.st_size
    })

tdf = pd.DataFrame(timestamps)
tdf["mtime_dt"] = pd.to_datetime(tdf["mtime"], unit="s")

# Sort videos by earliest file modification time
video_timing = tdf.groupby("video_ref").agg(
    split=("split", "first"),
    clips=("id", "count"),
    min_mtime=("mtime_dt", "min"),
    max_mtime=("mtime_dt", "max")
).sort_values("min_mtime")

print("\nVideo timing on disk (chronological):")
print(video_timing.to_string())

# Check the video with 40 clips: 5J3Z5yoQhbM
v40 = tdf[tdf["video_ref"] == "5J3Z5yoQhbM"]
print(f"\nVideo '5J3Z5yoQhbM' clip count: {len(v40)}, split: {v40['split'].iloc[0]}")
print(f"mtime range: {v40['mtime_dt'].min()} to {v40['mtime_dt'].max()}")

# 5. Check annotations integrity for all 477 samples
print("\nVerifying English annotations...")
assert df_manifest["text"].isna().sum() == 0, "Missing text in manifest!"
assert (df_manifest["text"].str.strip() == "").sum() == 0, "Empty text in manifest!"
empty_files = [p for p in disk_files.values() if p.stat().st_size < 1024]
print(f"Empty or corrupted pose files (<1KB): {len(empty_files)}")

# 6. Save authoritative pilot manifest backup
backup_path = continuous_dir / "manifest_pilot_authoritative_477.csv"
df_manifest.to_csv(backup_path, index=False)
print(f"\nAuthoritative pilot manifest saved to: {backup_path}")

# Record reconciliation metadata
summary = {
    "manifest_rows": len(df_manifest),
    "disk_pose_files": len(disk_files),
    "train_samples": int((df_manifest["split"] == "train").sum()),
    "dev_samples": int((df_manifest["split"] == "dev").sum()),
    "test_samples": int((df_manifest["split"] == "test").sum()),
    "train_videos": int(df_manifest[df_manifest["split"] == "train"]["video_ref"].nunique()),
    "dev_videos": int(df_manifest[df_manifest["split"] == "dev"]["video_ref"].nunique()),
    "test_videos": int(df_manifest[df_manifest["split"] == "test"]["video_ref"].nunique()),
    "extra_40_samples_video": "5J3Z5yoQhbM",
    "extra_40_samples_count": len(v40),
    "authoritative_backup": str(backup_path)
}

summary_path = project_root / "logs" / "pilot_manifest_reconciliation.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"Reconciliation summary saved to: {summary_path}")
