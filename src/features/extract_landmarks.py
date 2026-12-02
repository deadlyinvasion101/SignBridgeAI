"""SignBridge AI — Batch Landmark Extraction Pipeline.

Reads video entries from datasets/metadata/manifest.csv, runs MediaPipe
Tasks landmark tracking at target frame rate (15 FPS), normalizes features
into 108-D vectors, resamples each sequence to exactly 64 frames, and
saves processed features as NumPy array files (.npy) in datasets/processed/.

Usage:
    python src/features/extract_landmarks.py --config configs/pilot25.yaml
    python src/features/extract_landmarks.py --manifest datasets/metadata/manifest.csv --workers 4
"""

import argparse
import csv
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# Ensure package directory and project root are in sys.path
_this_dir = Path(__file__).resolve().parent
_project_root = _this_dir.parent.parent
_workspace_root = _project_root.parent
for _p in [str(_this_dir), str(_project_root), str(_workspace_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .landmarks import DEFAULT_MODEL_DIR, LandmarkExtractor, ensure_mediapipe_models
    from .processor import FEATURE_DIM, build_frame_features, resample_sequence
except ImportError:
    from landmarks import DEFAULT_MODEL_DIR, LandmarkExtractor, ensure_mediapipe_models
    from processor import FEATURE_DIM, build_frame_features, resample_sequence

DEFAULT_FPS = 15.0
DEFAULT_SEQ_LEN = 64


def process_single_video(
    rel_video_path: str,
    raw_dir: Path,
    out_dir: Path,
    target_fps: float = DEFAULT_FPS,
    seq_len: int = DEFAULT_SEQ_LEN,
    model_dir: Optional[Path] = None,
) -> Tuple[str, bool, Optional[str]]:
    """Extract features for a single video and save to destination .npy file."""
    src_video = raw_dir / rel_video_path
    if not src_video.exists():
        return rel_video_path, False, f"Source video missing: {src_video}"

    dest_file = out_dir / Path(rel_video_path).with_suffix(".npy")
    if dest_file.exists() and dest_file.stat().st_size > 0:
        # Already processed
        return rel_video_path, True, None

    dest_file.parent.mkdir(parents=True, exist_ok=True)

    # Initialize extractor for this process
    extractor = LandmarkExtractor(model_dir=model_dir) if model_dir else LandmarkExtractor()

    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        extractor.close()
        return rel_video_path, False, f"OpenCV failed to open: {src_video}"

    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    frame_step = 1.0 if not target_fps or target_fps >= src_fps else src_fps / target_fps

    frame_features_list = []
    current_index = 0
    next_sample = 0.0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            if current_index >= next_sample:
                next_sample += frame_step
                timestamp_ms = int(current_index * 1000.0 / src_fps)
                feat = extractor.extract_features(frame, timestamp_ms)
                frame_features_list.append(feat)

            current_index += 1
    except Exception as e:
        cap.release()
        extractor.close()
        return rel_video_path, False, f"Extraction error on frame {current_index}: {e}"
    finally:
        cap.release()
        extractor.close()

    if not frame_features_list:
        return rel_video_path, False, f"No frames extracted from {src_video}"

    # Stack into temporal sequence: (T, 108)
    sequence = np.stack(frame_features_list).astype(np.float32)

    # Resample to fixed temporal length: (seq_len, 108)
    resampled = resample_sequence(sequence, target_len=seq_len)

    # Save atomically
    temp_dest = dest_file.with_suffix(".part.npy")
    np.save(temp_dest, resampled)
    temp_dest.replace(dest_file)

    return rel_video_path, True, None


def run_extraction_pipeline(
    manifest_path: Path,
    raw_dir: Path,
    out_dir: Path,
    target_fps: float = DEFAULT_FPS,
    seq_len: int = DEFAULT_SEQ_LEN,
    workers: int = 2,
):
    """Orchestrate extraction across all manifest records."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    # Ensure MediaPipe model files are cached before starting worker pool
    print("=== SignBridge AI — Feature Extraction Pipeline ===")
    print(f"Manifest: {manifest_path}")
    print(f"Raw Videos: {raw_dir}")
    print(f"Output: {out_dir}")
    print(f"Sampling: {target_fps} FPS -> {seq_len} Frames x {FEATURE_DIM} Dimensions")

    model_dir = DEFAULT_MODEL_DIR
    ensure_mediapipe_models(model_dir)

    with open(manifest_path, "r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    print(f"\nDiscovered {len(records)} videos to process.")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check how many are already processed
    already_done = 0
    to_process = []
    for r in records:
        expected_dest = out_dir / Path(r["file"]).with_suffix(".npy")
        if expected_dest.exists() and expected_dest.stat().st_size > 0:
            already_done += 1
        else:
            to_process.append(r["file"])

    print(f"Already processed: {already_done}")
    print(f"Remaining to process: {len(to_process)}")

    if not to_process:
        print("All videos are already processed into feature arrays!")
        return

    start_time = time.time()
    successful = 0
    failed = 0

    if workers <= 1:
        # Sequential execution
        extractor = LandmarkExtractor(model_dir=model_dir)
        for rel_path in tqdm(to_process, desc="Extracting landmarks"):
            src_video = raw_dir / rel_path
            dest_file = out_dir / Path(rel_path).with_suffix(".npy")
            dest_file.parent.mkdir(parents=True, exist_ok=True)

            cap = cv2.VideoCapture(str(src_video))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
            frame_step = 1.0 if not target_fps or target_fps >= src_fps else src_fps / target_fps
            feats, idx, next_s = [], 0, 0.0

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx >= next_s:
                    next_s += frame_step
                    feats.append(extractor.extract_features(frame, int(idx * 1000.0 / src_fps)))
                idx += 1
            cap.release()

            if feats:
                seq = resample_sequence(np.stack(feats).astype(np.float32), seq_len)
                np.save(dest_file, seq)
                successful += 1
            else:
                failed += 1
        extractor.close()
    else:
        # Parallel multiprocessing across CPU cores
        print(f"Launching {workers} parallel extraction workers...")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    process_single_video,
                    rel_path,
                    raw_dir,
                    out_dir,
                    target_fps,
                    seq_len,
                    model_dir,
                ): rel_path
                for rel_path in to_process
            }

            with tqdm(total=len(to_process), desc="Extracting landmarks") as pbar:
                for future in as_completed(futures):
                    rel_path = futures[future]
                    try:
                        _, success, err = future.result()
                        if success:
                            successful += 1
                        else:
                            failed += 1
                            print(f"\n[Warning] Failed on {rel_path}: {err}")
                    except Exception as e:
                        failed += 1
                        print(f"\n[Error] Exception on {rel_path}: {e}")
                    pbar.update(1)

    elapsed_min = (time.time() - start_time) / 60.0
    print(f"\n--- Extraction Complete in {elapsed_min:.1f} minutes ---")
    print(f"Successfully processed: {successful + already_done} / {len(records)}")
    if failed > 0:
        print(f"Failed items: {failed}")

    # Generate processed manifest with .npy paths
    manifest_features_path = manifest_path.parent / "manifest_features.csv"
    feature_records = []
    for r in records:
        npy_rel = Path(r["file"]).with_suffix(".npy").as_posix()
        npy_full = out_dir / npy_rel
        if npy_full.exists():
            feature_records.append({
                "npy_file": npy_rel,
                "class_id": r["class_id"],
                "label": r["label"],
                "gloss": r["gloss"],
                "category": r["category"],
                "split": r["split"],
            })

    if feature_records:
        with open(manifest_features_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(feature_records[0].keys()))
            writer.writeheader()
            writer.writerows(feature_records)
        print(f"Feature manifest generated -> {manifest_features_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/pilot25.yaml", help="Path to experiment config YAML")
    parser.add_argument("--manifest", default="datasets/metadata/manifest.csv", help="Path to manifest CSV")
    parser.add_argument("--raw-dir", default="datasets/raw", help="Path to raw video directory")
    parser.add_argument("--out-dir", default="datasets/processed/pilot25", help="Output directory for .npy features")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel extraction processes")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent.parent

    def resolve(p_str: str) -> Path:
        p = Path(p_str)
        if p.is_absolute():
            return p
        if (Path.cwd() / p).exists():
            return (Path.cwd() / p).resolve()
        return (project_root / p).resolve()

    manifest_path = resolve(args.manifest)
    raw_dir = resolve(args.raw_dir)
    out_dir = resolve(args.out_dir)

    target_fps = DEFAULT_FPS
    seq_len = DEFAULT_SEQ_LEN

    # Read config overrides if provided
    config_path = resolve(args.config) if args.config else None
    if config_path and config_path.exists():
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            target_fps = float(cfg.get("features", {}).get("fps", DEFAULT_FPS))
            seq_len = int(cfg.get("features", {}).get("seq_len", DEFAULT_SEQ_LEN))
        except Exception:
            pass

    run_extraction_pipeline(
        manifest_path=manifest_path,
        raw_dir=raw_dir,
        out_dir=out_dir,
        target_fps=target_fps,
        seq_len=seq_len,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
