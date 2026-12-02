"""SignBridge AI — Phase 12.10 Incremental 300-D V2 Hybrid Extraction for Isolated ISL.

Extracts fresh 300-D V2 hybrid features (8 upper-body + 21 LH + 21 RH = 150 spatial
+ 150 velocity recomputed after V2 hybrid scale normalization, ZERO face landmarks)
for all verified local Pilot25 and fetched Stage-A-shared INCLUDE-263 videos.

Strictly preserves existing conversational datasets and checkpoints.
Stores extracted .npy arrays under datasets/processed/isolated_v2_p12_10/.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from p12_8_build_data_and_v2 import extract_raw_landmarks_video, normalize_raw_sequence_to_300d
from SignBridgeAI.src.conversational.p12_10_pretraining import (
    parse_include_folder_raw_label,
    resolve_stage_a_gloss_mapping,
)

SPLITS_DIR = PROJECT_ROOT / "datasets" / "splits"
RAW_PILOT_DIR = PROJECT_ROOT / "datasets" / "raw"
RAW_FETCH_DIR = PROJECT_ROOT / "datasets" / "raw_include_p12_10"
MANIFEST_PILOT_PATH = PROJECT_ROOT / "datasets" / "metadata" / "manifest.csv"
VOCAB_PATH = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_8" / "stage_a_gloss_vocab.json"

OUT_FEAT_DIR = PROJECT_ROOT / "datasets" / "processed" / "isolated_v2_p12_10"
OUT_MANIFEST_PATH = PROJECT_ROOT / "datasets" / "metadata" / "p12_10_isolated_manifest.csv"
LOGS_DIR = PROJECT_ROOT / "logs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def normalize_stem(path: str) -> str:
    parts = str(Path(path).with_suffix("")).replace("\\", "/").replace("_", " ").split("/")
    return "/".join(" ".join(p.lower().split()) for p in parts if p.strip())


def load_official_include_splits() -> Dict[str, str]:
    splits = {}
    for sp in ["train", "val", "test"]:
        for line in (SPLITS_DIR / f"include_{sp}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip().replace("\\", "/")
            if line:
                splits[normalize_stem(line)] = sp
    return splits


def extract_single_video_worker(item: Dict) -> Dict:
    video_path = Path(item["abs_video_path"])
    out_npy = Path(item["abs_feature_path"])
    out_npy.parent.mkdir(parents=True, exist_ok=True)

    file_hash = sha256_file(video_path)
    size_bytes = video_path.stat().st_size

    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cap.release()

    if out_npy.exists():
        arr = np.load(out_npy)
        if arr.ndim == 2 and arr.shape[1] == 300 and arr.shape[0] >= 3 and np.isfinite(arr).all():
            return {
                **item,
                "video_sha256": file_hash,
                "size_bytes": size_bytes,
                "width": width,
                "height": height,
                "fps": round(cap_fps, 3),
                "num_frames": int(arr.shape[0]),
                "missing_shoulder_frames": -1,
                "missing_hip_frames": -1,
                "clamped_frames": -1,
                "status": "REUSED_EXISTING",
            }

    raw_pts, fps = extract_raw_landmarks_video(video_path)
    if raw_pts.ndim != 3 or raw_pts.shape[0] < 3 or raw_pts.shape[1:] != (50, 3):
        return {**item, "video_sha256": file_hash, "status": f"FAILED_BAD_SHAPE_{getattr(raw_pts, 'shape', None)}"}

    feats_v2, stats = normalize_raw_sequence_to_300d(raw_pts, mode="v2")
    if not np.isfinite(feats_v2).all() or np.allclose(feats_v2[:, :150], 0.0):
        return {**item, "video_sha256": file_hash, "status": "FAILED_INVALID_OR_ALL_ZERO"}

    tmp = out_npy.with_suffix(".npy.tmp")
    with open(tmp, "wb") as f:
        np.save(f, feats_v2.astype(np.float32))
    tmp.replace(out_npy)

    return {
        **item,
        "video_sha256": file_hash,
        "size_bytes": size_bytes,
        "width": width,
        "height": height,
        "fps": round(float(fps), 3),
        "num_frames": int(feats_v2.shape[0]),
        "missing_shoulder_frames": int(stats["missing_shoulder_frames"]),
        "missing_hip_frames": int(stats["missing_hip_frames"]),
        "clamped_frames": int(stats["clamped_frames"]),
        "status": "EXTRACTED_OK",
    }


def build_candidate_inventory() -> List[Dict]:
    vocab_data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    stage_a_tokens = set(vocab_data["stoi"].keys()) - {"<BLANK>"}
    inc_splits = load_official_include_splits()
    inc50_splits = {}
    for sp in ["train", "val", "test"]:
        for line in (SPLITS_DIR / f"include50_{sp}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip().replace("\\", "/")
            if line:
                inc50_splits[normalize_stem(line)] = sp

    candidates = []
    seen_stems = set()

    # 1. Local Pilot25 files in datasets/raw/
    for cat in ["Adjectives", "Greetings", "Jobs", "People", "Places", "Pronouns"]:
        cdir = RAW_PILOT_DIR / cat
        if not cdir.exists():
            continue
        for p in sorted(cdir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".mov", ".mp4"):
                continue
            rel = str(p.relative_to(RAW_PILOT_DIR)).replace("\\", "/")
            st = normalize_stem(rel)
            base = "/".join(rel.split("/")[:2])
            if st not in inc_splits:
                continue
            split = inc_splits[st]
            raw_lbl = parse_include_folder_raw_label(base)
            canon_gloss, note = resolve_stage_a_gloss_mapping(base, stage_a_tokens)
            npy_rel = str(Path("processed/isolated_v2_p12_10") / Path(rel).with_suffix(".npy")).replace("\\", "/")
            candidates.append({
                "sample_id": f"iso_{Path(base).parent.name}_{Path(base).name}_{p.stem}".replace(" ", "_").replace(".", ""),
                "source_subset": "pilot25_local",
                "rel_video_path": rel,
                "abs_video_path": str(p),
                "feature_path_v2": npy_rel,
                "abs_feature_path": str(PROJECT_ROOT / "datasets" / npy_rel),
                "folder_rel": base,
                "category": cat,
                "raw_label": raw_lbl,
                "isolated_class_name": base,
                "canonical_stage_a_gloss": canon_gloss or "",
                "is_shared_with_stage_a": canon_gloss is not None,
                "mapping_note": note,
                "in_include50": st in inc50_splits,
                "in_include263": True,
                "split": split,
                "split_source": "official_include",
                "signer_id": "include_unannotated",
            })
            seen_stems.add(st)

    # 2. Fetched Stage-A-shared INCLUDE-263 files in datasets/raw_include_p12_10/
    if RAW_FETCH_DIR.exists():
        for p in sorted(RAW_FETCH_DIR.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".mov", ".mp4"):
                continue
            rel = str(p.relative_to(RAW_FETCH_DIR)).replace("\\", "/")
            st = normalize_stem(rel)
            if st in seen_stems or st not in inc_splits:
                continue
            base = "/".join(rel.split("/")[:2])
            cat = base.split("/")[0]
            raw_lbl = parse_include_folder_raw_label(base)
            canon_gloss, note = resolve_stage_a_gloss_mapping(base, stage_a_tokens)
            npy_rel = str(Path("processed/isolated_v2_p12_10") / Path(rel).with_suffix(".npy")).replace("\\", "/")
            extra_tag = "_extra" if "/extra/" in rel.lower() else ""
            candidates.append({
                "sample_id": f"iso_{cat}_{Path(base).name}{extra_tag}_{p.stem}".replace(" ", "_").replace(".", ""),
                "source_subset": "include263_shared_fetch",
                "rel_video_path": rel,
                "abs_video_path": str(p),
                "feature_path_v2": npy_rel,
                "abs_feature_path": str(PROJECT_ROOT / "datasets" / npy_rel),
                "folder_rel": base,
                "category": cat,
                "raw_label": raw_lbl,
                "isolated_class_name": base,
                "canonical_stage_a_gloss": canon_gloss or "",
                "is_shared_with_stage_a": canon_gloss is not None,
                "mapping_note": note,
                "in_include50": st in inc50_splits,
                "in_include263": True,
                "split": inc_splits[st],
                "split_source": "official_include",
                "signer_id": "include_unannotated",
            })
            seen_stems.add(st)

    return candidates


def main():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FEAT_DIR.mkdir(parents=True, exist_ok=True)

    candidates = build_candidate_inventory()
    print(f"Prepared {len(candidates)} candidate isolated videos for 300-D V2 extraction.")

    workers = min(6, max(2, (os.cpu_count() or 4) // 3))
    print(f"Running incremental MediaPipe V2 extraction with {workers} workers ...")
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(extract_single_video_worker, item) for item in candidates]
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            if idx % 100 == 0 or idx == len(candidates):
                ok_cnt = sum(1 for r in results if r["status"] in ("EXTRACTED_OK", "REUSED_EXISTING"))
                print(f"  [{idx}/{len(candidates)}] usable={ok_cnt} elapsed={time.time()-t0:.1f}s", flush=True)

    df = pd.DataFrame(results).sort_values(["isolated_class_name", "split", "rel_video_path"]).reset_index(drop=True)

    # Check exact file hash deduplication across all splits
    usable = df[df["status"].isin(["EXTRACTED_OK", "REUSED_EXISTING"])].copy()
    dup_hashes = usable[usable.duplicated(subset=["video_sha256"], keep=False)]
    cross_split_dups = 0
    if not dup_hashes.empty:
        for h, grp in dup_hashes.groupby("video_sha256"):
            if grp["split"].nunique() > 1:
                cross_split_dups += 1
                print(f"WARNING cross-split SHA256 duplicate {h}: {grp[['rel_video_path', 'split']].to_dict('records')}")
        # Drop exact hash duplicates keeping first deterministic entry
        usable = usable.drop_duplicates(subset=["video_sha256"], keep="first").reset_index(drop=True)

    # Assign stable contiguous isolated class IDs sorted by folder name
    classes = sorted(usable["isolated_class_name"].unique().tolist())
    cls_to_id = {c: i for i, c in enumerate(classes)}
    usable["isolated_class_id"] = usable["isolated_class_name"].map(cls_to_id)

    # Drop absolute temporary path columns from persisted CSV? Keep clean relative paths + SHA256
    save_cols = [
        "sample_id", "isolated_class_id", "isolated_class_name", "raw_label", "category",
        "canonical_stage_a_gloss", "is_shared_with_stage_a", "mapping_note",
        "source_subset", "rel_video_path", "feature_path_v2", "split", "split_source",
        "signer_id", "in_include50", "in_include263", "video_sha256", "size_bytes",
        "width", "height", "fps", "num_frames", "missing_shoulder_frames",
        "missing_hip_frames", "clamped_frames", "status",
    ]
    usable[save_cols].to_csv(OUT_MANIFEST_PATH, index=False)

    audit = {
        "feature_schema": "SignBridgeAI_Conversational_300D_V2_Hybrid",
        "facial_landmarks_included": False,
        "total_candidates": len(candidates),
        "usable_unique_videos": len(usable),
        "failed_count": int((~df["status"].isin(["EXTRACTED_OK", "REUSED_EXISTING"])).sum()),
        "failed_samples": df[~df["status"].isin(["EXTRACTED_OK", "REUSED_EXISTING"])][["rel_video_path", "status"]].to_dict("records"),
        "duplicate_sha256_rows_removed": int(len(df[df["status"].isin(["EXTRACTED_OK", "REUSED_EXISTING"])]) - len(usable)),
        "cross_split_sha256_duplicates": cross_split_dups,
        "total_classes": len(classes),
        "shared_stage_a_classes": int(usable[usable["is_shared_with_stage_a"]]["isolated_class_name"].nunique()),
        "shared_stage_a_videos": int(usable[usable["is_shared_with_stage_a"]].shape[0]),
        "split_counts": usable["split"].value_counts().to_dict(),
        "source_subset_counts": usable["source_subset"].value_counts().to_dict(),
        "status_counts": df["status"].value_counts().to_dict(),
        "frame_length_stats": {
            "min": int(usable["num_frames"].min()),
            "median": float(usable["num_frames"].median()),
            "mean": round(float(usable["num_frames"].mean()), 2),
            "max": int(usable["num_frames"].max()),
        },
        "extraction_elapsed_sec": round(time.time() - t0, 2),
        "output_manifest": str(OUT_MANIFEST_PATH.relative_to(PROJECT_ROOT)),
        "output_features_dir": str(OUT_FEAT_DIR.relative_to(PROJECT_ROOT)),
    }
    (LOGS_DIR / "p12_10_feature_extraction_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "failed_samples"}, indent=2))
    if cross_split_dups > 0:
        raise RuntimeError(f"Blocked due to {cross_split_dups} cross-split duplicate videos!")


if __name__ == "__main__":
    main()
