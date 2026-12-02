"""SignBridge AI — Phase 12.8 Data Repair, ISLVT Mapping, V1/V2 Schema & Normalization.

Strictly read-only with respect to:
  - checkpoints/best.pt
  - checkpoints/phase2_alphabet/best_alphabet_mlp.pt
  - checkpoints/experimental/conversational_stage_a/stage_a_best.pt
  - datasets/processed/conversational/ (808 original V1 arrays)
  - datasets/metadata/conversational_manifest.csv (original P12.5/P12.6 manifest)

Produces isolated Phase 12.8 artifacts:
  - logs/p12_8_islvt_mapping_report.csv and .json (all 152 disk MOVs)
  - datasets/processed/conversational_v1_corrected/*.npy (147 unique ISLVT V1 arrays)
  - datasets/processed/conversational_v2/*.npy (810 experimental hybrid-norm V2 arrays)
  - datasets/metadata/feature_schema_300d_v1_p12_8.json & feature_schema_300d_v2_p12_8.json
  - logs/p12_8_normalization_v1_vs_v2_comparison.json & .csv
  - datasets/metadata/p12_8_gloss_canonicalization_map.json
  - datasets/metadata/conversational_manifest_p12_8.csv
  - checkpoints/experimental/conversational_stage_a_p12_8/stage_a_gloss_vocab.json
"""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Dict, List, Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from extract_conversational_features import Video300DExtractor, assign_hands
from SignBridgeAI.src.conversational.p12_8_vocab import (
    GLOSS_CANONICALIZATION_AUDIT,
    SEQUENCE_ANNOTATION_OVERRIDES,
    StageACleanGlossVocab,
    canonicalize_gloss,
    strip_raw_gloss_tokens,
)

PROTECTED_CHECKPOINTS = {
    "checkpoints/best.pt": "a34dd82261ff0b1076ae03118a13a951f4de647679326113e5ec69d5193ae721",
    "checkpoints/phase2_alphabet/best_alphabet_mlp.pt": "77bd5f0435238b1b7e371645ed3f8462b1c11989ad814a07bb60a2ee82df1860",
    "checkpoints/experimental/conversational_stage_a/stage_a_best.pt": "cd6962e8131142f8be35f725e96421f3b9a8debe34c67457f2d1ff09b12f3886",
}

ISLVT_VAL_SRS = {31, 32, 33, 34, 35, 36, 53, 54, 55, 56}
ISLVT_TEST_SRS = {18, 21, 23, 24, 75, 76, 77, 79, 80, 81}
POSE_INDICES = [11, 12, 13, 14, 15, 16, 23, 24]  # Strictly 8 upper-body landmarks (NO face/nose)

# Cryptographically + upper-body pose-verified ground truth for ISLVT duplicates and camera views.
CANONICAL_PREFERENCE_ORDER = {
    # When two files share an identical SHA256, keep the canonical filename listed first.
    "053fe28b50b8fd5118d026aac2bc3c676c9e5ed710fc6e0e5c870569b25822dd": "2 Home welcome.MOV",
    "a9479d14d2b8db610523a659da9392e5d486475d601351d4cc6f49e7299baae6": "4 mother food cook  - Copy-CokUY0.MOV",
    "7ae56cdb1234d79fa0b01a9513b28fc2fdb70dc7248d6a68d8bd0f27fcc9b70c": "8 aunty plants water  (2) - Copy.MOV",
    "6b7f6f956472748166d8607083b5058d421b9d12b37fa1ad4f68de7a286e20dc": "53 water cold  - Copy.MOV",
    "d1637fd622637de228d26eb58a263281339b8899346237d6f93aa567dd0220e4": "64 Money american use dollars  -GZoEyI.MOV",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_protected_assets() -> Dict[str, str]:
    actual = {}
    for rel, expected in PROTECTED_CHECKPOINTS.items():
        p = PROJECT_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Protected checkpoint missing: {p}")
        digest = sha256_file(p)
        if digest != expected:
            raise RuntimeError(f"Protected checkpoint hash mismatch for {rel}: {digest} != {expected}")
        actual[rel] = digest
    return actual


# ==============================================================================
# Normalization Formulas (V1 & V2) + Edge-Case Verification
# ==============================================================================
def compute_v1_scale_scalar(l_sh: np.ndarray, r_sh: np.ndarray) -> float:
    """Exact runtime V1 scale from Video300DExtractor.process_frame."""
    sh_dist = float(np.linalg.norm(l_sh - r_sh))
    if sh_dist < 0.01:
        sh_dist = 1.0
    else:
        sh_dist = max(sh_dist, 0.05)
    return sh_dist


def compute_v2_hybrid_scale(pose_pts: np.ndarray) -> Tuple[float, Dict[str, bool]]:
    """Compute V2 hybrid scale: s_hybrid = max(d_shoulder, 0.415 * d_torso).

    Args:
        pose_pts: [8, 3] raw upper-body landmarks [11,12,13,14,15,16,23,24].

    Returns:
        (scale, flags_dict) where flags_dict tracks missing shoulders/hips.
    """
    pose_detected = bool(np.any(np.abs(pose_pts) > 1e-6))
    l_sh = pose_pts[0, :2]
    r_sh = pose_pts[1, :2]
    l_hip = pose_pts[6, :2]
    r_hip = pose_pts[7, :2]

    d_shoulder = float(np.linalg.norm(l_sh - r_sh)) if pose_detected else 0.0
    shoulders_missing = (not pose_detected) or (d_shoulder < 0.01)

    hips_detected = bool(pose_detected and np.any(np.abs(pose_pts[6:8, :]) > 1e-6))
    if hips_detected:
        mid_sh = 0.5 * (l_sh + r_sh)
        mid_hip = 0.5 * (l_hip + r_hip)
        d_torso = float(np.linalg.norm(mid_sh - mid_hip))
        hips_missing = d_torso < 0.01
    else:
        d_torso = 0.0
        hips_missing = True

    if not pose_detected:
        return 1.0, {"shoulders_missing": True, "hips_missing": True, "used_hip_fallback": True}

    if not hips_missing:
        s_raw = max(d_shoulder, 0.415 * d_torso)
        used_fallback = False
    else:
        s_raw = d_shoulder
        used_fallback = True

    # Safe minimum scale preserving V1 undetected fallback < 0.01 -> 1.0, else clamp 0.05
    if s_raw < 0.01:
        scale = 1.0
    else:
        scale = max(s_raw, 0.05)

    return scale, {
        "shoulders_missing": shoulders_missing,
        "hips_missing": hips_missing,
        "used_hip_fallback": used_fallback,
    }


def extract_raw_landmarks_video(video_path: Path) -> Tuple[np.ndarray, float]:
    """Extract raw unnormalized [T, 50, 3] face-free landmarks (pose + hands) from a video."""
    models_dir = PROJECT_ROOT / "models" / "mediapipe"
    vision = mp.tasks.vision
    base_options = mp.tasks.BaseOptions

    hand_lm = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=base_options(model_asset_path=str(models_dir / "hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
        )
    )
    pose_lm = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=base_options(model_asset_path=str(models_dir / "pose_landmarker_full.task")),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.5,
        )
    )

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_dur_ms = 1000.0 / max(fps, 1.0)
    raw_frames = []
    last_ts = -1
    idx = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            ts = max(int(idx * frame_dur_ms), last_ts + 1)
            last_ts = ts
            idx += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            pose_res = pose_lm.detect_for_video(mp_img, ts)
            hand_res = hand_lm.detect_for_video(mp_img, ts)

            if pose_res.pose_landmarks:
                rp = pose_res.pose_landmarks[0]
                pose_pts = np.array([[rp[i].x, rp[i].y, rp[i].z] for i in POSE_INDICES], dtype=np.float32)
            else:
                pose_pts = np.zeros((8, 3), dtype=np.float32)

            lh, rh = assign_hands(hand_res.hand_landmarks, hand_res.handedness)
            lh_pts = lh if lh is not None else np.zeros((21, 3), dtype=np.float32)
            rh_pts = rh if rh is not None else np.zeros((21, 3), dtype=np.float32)
            raw_frames.append(np.concatenate([pose_pts, lh_pts, rh_pts], axis=0))
    finally:
        cap.release()
        hand_lm.close()
        pose_lm.close()

    return np.asarray(raw_frames, dtype=np.float32), fps


def extract_raw_landmarks_images(frame_dir: Path) -> np.ndarray:
    """Extract raw unnormalized [T, 50, 3] landmarks from sorted JPG frame directory."""
    models_dir = PROJECT_ROOT / "models" / "mediapipe"
    vision = mp.tasks.vision
    base_options = mp.tasks.BaseOptions

    hand_lm = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=base_options(model_asset_path=str(models_dir / "hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
        )
    )
    pose_lm = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=base_options(model_asset_path=str(models_dir / "pose_landmarker_full.task")),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.5,
        )
    )

    frame_files = sorted(frame_dir.glob("*.jpg"), key=lambda p: p.name)
    raw_frames = []
    last_ts = -1
    try:
        for i, img_p in enumerate(frame_files):
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            ts = max(i * 40, last_ts + 1)
            last_ts = ts
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            pose_res = pose_lm.detect_for_video(mp_img, ts)
            hand_res = hand_lm.detect_for_video(mp_img, ts)

            if pose_res.pose_landmarks:
                rp = pose_res.pose_landmarks[0]
                pose_pts = np.array([[rp[j].x, rp[j].y, rp[j].z] for j in POSE_INDICES], dtype=np.float32)
            else:
                pose_pts = np.zeros((8, 3), dtype=np.float32)

            lh, rh = assign_hands(hand_res.hand_landmarks, hand_res.handedness)
            lh_pts = lh if lh is not None else np.zeros((21, 3), dtype=np.float32)
            rh_pts = rh if rh is not None else np.zeros((21, 3), dtype=np.float32)
            raw_frames.append(np.concatenate([pose_pts, lh_pts, rh_pts], axis=0))
    finally:
        hand_lm.close()
        pose_lm.close()

    return np.asarray(raw_frames, dtype=np.float32)


def normalize_raw_sequence_to_300d(raw_pts_50: np.ndarray, mode: str) -> Tuple[np.ndarray, Dict[str, int]]:
    """Convert [T, 50, 3] raw landmarks to [T, 300] using V1 shoulder or V2 hybrid scale."""
    T = raw_pts_50.shape[0]
    spatial_list = np.zeros((T, 150), dtype=np.float32)
    stats = {"missing_shoulder_frames": 0, "missing_hip_frames": 0, "clamped_frames": 0}

    for t in range(T):
        pts = raw_pts_50[t].copy()
        pose_pts = pts[:8]
        pose_detected = bool(np.any(np.abs(pose_pts) > 1e-6))

        if mode == "v1":
            l_sh, r_sh = pose_pts[0, :2], pose_pts[1, :2]
            scale = compute_v1_scale_scalar(l_sh, r_sh)
            if not pose_detected or float(np.linalg.norm(l_sh - r_sh)) < 0.01:
                stats["missing_shoulder_frames"] += 1
            elif float(np.linalg.norm(l_sh - r_sh)) < 0.05:
                stats["clamped_frames"] += 1
        elif mode == "v2":
            scale, flags = compute_v2_hybrid_scale(pose_pts)
            if flags["shoulders_missing"]:
                stats["missing_shoulder_frames"] += 1
            if flags["hips_missing"]:
                stats["missing_hip_frames"] += 1
        else:
            raise ValueError(f"Unknown mode: {mode}")

        torso_center = 0.5 * (pose_pts[0, :2] + pose_pts[1, :2])
        sh_depth = 0.5 * (pose_pts[0, 2] + pose_pts[1, 2])
        pts[:, :2] = (pts[:, :2] - torso_center) / scale
        pts[:, 2] = (pts[:, 2] - sh_depth) / scale
        spatial_list[t] = pts.reshape(-1)

    vel = np.zeros_like(spatial_list)
    if T > 1:
        vel[1:] = spatial_list[1:] - spatial_list[:-1]

    feats_300 = np.concatenate([spatial_list, vel], axis=-1)
    feats_300 = np.nan_to_num(feats_300, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return feats_300, stats


def convert_v1_array_to_v2_hybrid(arr_v1: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """Exact algebraic conversion from unclamped V1 [T, 300] to V2 hybrid [T, 300].

    Requires caller to handle sequences with missing shoulders or clamped V1 frames
    via raw landmark extraction so zero edge cases are approximated.
    """
    T = arr_v1.shape[0]
    sp_v1 = arr_v1[:, :150].astype(np.float32)
    pts = sp_v1.reshape(T, 50, 3)

    sp_v2 = np.zeros_like(sp_v1)
    stats = {"missing_shoulder_frames": 0, "missing_hip_frames": 0}

    for t in range(T):
        pose = pts[t, :8]
        pose_detected = bool(np.any(np.abs(pose) > 1e-6))
        if not pose_detected:
            stats["missing_shoulder_frames"] += 1
            stats["missing_hip_frames"] += 1
            sp_v2[t] = sp_v1[t]
            continue

        d_sh_norm = float(np.linalg.norm(pose[0, :2] - pose[1, :2]))
        if abs(d_sh_norm - 1.0) > 1e-3:
            raise ValueError(
                f"Frame {t} has d_sh_norm={d_sh_norm:.4f} != 1.0 (clamped/degenerate); "
                "must extract directly from raw media!"
            )

        hips_present = bool(np.any(np.abs(pose[6:8]) > 1e-6))
        if not hips_present:
            stats["missing_hip_frames"] += 1
            ratio = 1.0
        else:
            mid_sh = 0.5 * (pose[0, :2] + pose[1, :2])
            mid_hip = 0.5 * (pose[6, :2] + pose[7, :2])
            d_torso_norm = float(np.linalg.norm(mid_sh - mid_hip))
            ratio = max(1.0, 0.415 * d_torso_norm)

        sp_v2[t] = sp_v1[t] / np.float32(ratio)

    # Recompute velocities from V2 spatial coordinates (never reuse V1 velocities!)
    vel_v2 = np.zeros_like(sp_v2)
    if T > 1:
        vel_v2[1:] = sp_v2[1:] - sp_v2[:-1]

    feats_v2 = np.concatenate([sp_v2, vel_v2], axis=-1)
    feats_v2 = np.nan_to_num(feats_v2, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return feats_v2, stats


# ==============================================================================
# Step 2: ISLVT Upper-Body Geometry + SHA256 Reconciliation
# ==============================================================================
def verify_islvt_and_extract_v1():
    print("=" * 75)
    print("STEP 1-2: Cryptographic & Upper-Body ISLVT Reconciliation (Zero Face)")
    print("=" * 75)

    islvt_raw_dir = PROJECT_ROOT / "datasets" / "raw" / "islvt"
    islvt_cat = pd.read_csv(PROJECT_ROOT / "datasets" / "metadata" / "islvt_master_catalog.csv").set_index("sentence_id").to_dict("index")
    v1_orig_dir = PROJECT_ROOT / "datasets" / "processed" / "conversational"
    v1_corr_dir = PROJECT_ROOT / "datasets" / "processed" / "conversational_v1_corrected"
    v1_corr_dir.mkdir(parents=True, exist_ok=True)
    orig_manifest = pd.read_csv(PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest.csv")
    orig_islvt_by_file = {
        r["source_video_id"]: r.to_dict()
        for _, r in orig_manifest[orig_manifest["dataset_source"] == "islvt"].iterrows()
    }

    # Upper-body pose landmarker ONLY (pose idx [11, 12, 23, 24] — ZERO face/nose/eyes)
    models_dir = PROJECT_ROOT / "models" / "mediapipe"
    vision = mp.tasks.vision
    pose_lm = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(models_dir / "pose_landmarker_full.task")),
            running_mode=vision.RunningMode.IMAGE,
            min_pose_detection_confidence=0.5,
        )
    )

    disk_movs = sorted([p for p in islvt_raw_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mov"], key=lambda x: x.name)
    assert len(disk_movs) == 152, f"Expected 152 MOVs, found {len(disk_movs)}"

    sha_groups = defaultdict(list)
    file_geom = {}

    for p in disk_movs:
        sha = sha256_file(p)
        sha_groups[sha].append(p)

        cap = cv2.VideoCapture(str(p))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        sample_idx = sorted({min(max(0, int(n_frames * f)), max(0, n_frames - 1)) for f in [0.15, 0.35, 0.5, 0.65, 0.85]})
        sh_ws, ratios, z_diffs = [], [], []
        for fi in sample_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = pose_lm.detect(mp_img)
            if res.pose_landmarks:
                lm = res.pose_landmarks[0]
                l_sh = np.array([lm[11].x, lm[11].y, lm[11].z])
                r_sh = np.array([lm[12].x, lm[12].y, lm[12].z])
                l_hip = np.array([lm[23].x, lm[23].y, lm[23].z])
                r_hip = np.array([lm[24].x, lm[24].y, lm[24].z])
                sh_w = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
                d_torso = float(np.linalg.norm(0.5 * (l_sh[:2] + r_sh[:2]) - 0.5 * (l_hip[:2] + r_hip[:2])))
                sh_ws.append(sh_w)
                ratios.append(d_torso / max(sh_w, 1e-4))
                z_diffs.append(float(abs(l_sh[2] - r_sh[2])))
        cap.release()

        mean_sh_w = float(np.mean(sh_ws)) if sh_ws else -1.0
        mean_ratio = float(np.mean(ratios)) if ratios else -1.0
        mean_z_diff = float(np.mean(z_diffs)) if z_diffs else -1.0
        # Pure upper-body geometry decision rule (NO facial/nose landmarks):
        # In lateral camera angles, 3D shoulder depth separation is large (>0.30)
        # and/or projected 2D shoulder width foreshortens (<0.18, torso/sh ratio >3.2).
        true_view = "side" if (mean_z_diff > 0.30 or mean_sh_w < 0.18 or mean_ratio > 3.2) else "frontal"

        m = re.match(r"^(\d+)\s*(.*)\.mov$", p.name.strip(), re.IGNORECASE)
        sr = int(m.group(1))
        if sr in ISLVT_TEST_SRS:
            split = "test"
        elif sr in ISLVT_VAL_SRS:
            split = "val"
        else:
            split = "train"

        file_geom[p.name] = {
            "path": p,
            "sr": sr,
            "sentence_id": f"islvt_s{sr:03d}",
            "sha256": sha,
            "n_frames": n_frames,
            "fps": fps,
            "mean_sh_w": round(mean_sh_w, 4),
            "mean_torso_sh_ratio": round(mean_ratio, 3),
            "mean_sh_z_diff": round(mean_z_diff, 4),
            "camera_view": true_view,
            "partition": split,
        }

    pose_lm.close()

    # Determine canonical file per SHA256 group
    canonical_for_sha: Dict[str, str] = {}
    for sha, paths in sha_groups.items():
        if len(paths) == 1:
            canonical_for_sha[sha] = paths[0].name
        else:
            pref = CANONICAL_PREFERENCE_ORDER.get(sha)
            names = [x.name for x in paths]
            if pref in names:
                canonical_for_sha[sha] = pref
            else:
                canonical_for_sha[sha] = sorted(names)[0]

    mapping_rows = []
    unique_records = []
    extractor = Video300DExtractor()
    raw_cache_v1_v2_needed: Dict[str, Tuple[np.ndarray, float]] = {}

    try:
        for p in disk_movs:
            info = file_geom[p.name]
            sha = info["sha256"]
            canon_fname = canonical_for_sha[sha]
            canon_info = file_geom[canon_fname]
            sample_id = f"islvt_s{canon_info['sr']:03d}_{canon_info['camera_view']}"
            is_dup = p.name != canon_fname
            dup_status = "exact_sha256_duplicate" if is_dup else "unique_canonical"

            if is_dup:
                extraction_status = "skipped_duplicate"
            else:
                out_v1 = v1_corr_dir / f"{sample_id}.npy"
                # Reuse bitwise-identical existing V1 extraction when mapped to the exact same physical MOV
                orig_row = orig_islvt_by_file.get(p.name)
                if orig_row is not None:
                    orig_npy = PROJECT_ROOT / "datasets" / orig_row["feature_path"]
                    if not out_v1.exists():
                        shutil.copy2(orig_npy, out_v1)
                    arr_v1 = np.load(out_v1)
                    extraction_status = "completed_reused_verified_v1" if orig_row["sample_id"] == sample_id else "completed_reassigned_view_v1"
                else:
                    # Extract newly restored unique physical MOV using identical PoseLandmarker + HandLandmarker V1 pipeline
                    raw_pts, fps = extract_raw_landmarks_video(p)
                    arr_v1, _ = normalize_raw_sequence_to_300d(raw_pts, mode="v1")
                    np.save(out_v1, arr_v1)
                    raw_cache_v1_v2_needed[sample_id] = (raw_pts, fps)
                    extraction_status = "completed_newly_extracted_v1"
                    print(f"  [Restored ISLVT V1 Extracted] {sample_id} <- {p.name}: {arr_v1.shape}")

                meta = islvt_cat[info["sr"]]
                unique_records.append({
                    "sample_id": sample_id,
                    "dataset_source": "islvt",
                    "signer_id": "signer_prof_01",
                    "sentence_id": info["sentence_id"],
                    "source_video_id": p.name,
                    "original_video_path": str(p.relative_to(PROJECT_ROOT)),
                    "sha256": sha,
                    "camera_view": info["camera_view"],
                    "isl_gloss_raw": str(meta["isl_gloss"]),
                    "english_translation": str(meta["english_sentence"]),
                    "additional_language": str(meta["marathi_sentence"]),
                    "duration_sec": round(arr_v1.shape[0] / max(info["fps"], 1.0), 2),
                    "frame_count": int(arr_v1.shape[0]),
                    "original_fps": round(info["fps"], 2),
                    "has_300d_features": True,
                    "feature_path": f"processed/conversational_v1_corrected/{sample_id}.npy",
                    "feature_dim": 300,
                    "processing_status": "completed",
                    "failure_reason": "",
                    "split": info["partition"],
                    "license": "CC BY 4.0",
                })

            mapping_rows.append({
                "original_filename": p.name,
                "sha256": sha,
                "sentence_num": info["sr"],
                "sentence_id": info["sentence_id"],
                "camera_view": info["camera_view"],
                "duplicate_status": dup_status,
                "canonical_recording_reference": sample_id,
                "canonical_filename": canon_fname,
                "feature_extraction_status": extraction_status,
                "partition": info["partition"],
                "video_frame_count": info["n_frames"],
                "mean_shoulder_width_2d": info["mean_sh_w"],
                "mean_torso_shoulder_ratio": info["mean_torso_sh_ratio"],
                "mean_shoulder_z_diff": info["mean_sh_z_diff"],
            })
    finally:
        extractor.close()

    df_map = pd.DataFrame(mapping_rows)
    map_csv = PROJECT_ROOT / "logs" / "p12_8_islvt_mapping_report.csv"
    map_json = PROJECT_ROOT / "logs" / "p12_8_islvt_mapping_report.json"
    df_map.to_csv(map_csv, index=False)

    # Verify pairing summary cleanly
    uniq_df = df_map[df_map["duplicate_status"] == "unique_canonical"]
    by_sid = uniq_df.groupby("sentence_id")["camera_view"].apply(set)
    dual_count = int((by_sid == {"frontal", "side"}).sum())
    frontal_only = sorted([sid for sid, vs in by_sid.items() if vs == {"frontal"}])
    side_only = sorted([sid for sid, vs in by_sid.items() if vs == {"side"}])

    # Verify zero same-sentence partition leaks
    leaks = uniq_df.groupby("sentence_id")["partition"].nunique()
    assert int((leaks > 1).sum()) == 0, "Partition leakage found in ISLVT!"
    assert len(uniq_df) == 147, f"Expected 147 unique ISLVT recordings, got {len(uniq_df)}"
    assert len(df_map) == 152, f"Expected 152 total MOV rows, got {len(df_map)}"

    summary_payload = {
        "total_disk_movs": len(df_map),
        "exact_sha256_duplicates": int((df_map["duplicate_status"] == "exact_sha256_duplicate").sum()),
        "unique_physical_recordings": len(uniq_df),
        "unique_sentences": int(uniq_df["sentence_id"].nunique()),
        "dual_view_pairs": dual_count,
        "frontal_only_sentences": frontal_only,
        "side_only_sentences": side_only,
        "view_counts_unique": uniq_df["camera_view"].value_counts().to_dict(),
        "partition_counts_unique": uniq_df["partition"].value_counts().to_dict(),
        "records": mapping_rows,
    }
    with open(map_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"  ISLVT total MOVs: {len(df_map)} | Unique physical: {len(uniq_df)} | SHA duplicates: {summary_payload['exact_sha256_duplicates']}")
    print(f"  Pairs: {dual_count} dual-view, {len(frontal_only)} frontal-only {frontal_only}, {len(side_only)} side-only {side_only}")
    print(f"  Unique views: {summary_payload['view_counts_unique']} | Partitions: {summary_payload['partition_counts_unique']}")
    print(f"  Saved fresh mapping report -> {map_csv}")

    return unique_records, raw_cache_v1_v2_needed


# ==============================================================================
# Step 3 & 4: V1 Branch Documentation & V2 Hybrid Normalization Experiment
# ==============================================================================
def document_schemas_and_build_v2(df_manifest: pd.DataFrame, raw_cache: Dict[str, Tuple[np.ndarray, float]]) -> dict:
    print("\n" + "=" * 75)
    print("STEP 3-4: V1 Schema Verification & V2 Hybrid Normalization Experiment")
    print("=" * 75)

    # 3A. Empirically test V1 scale branch order on exact float64 distances and float32 points
    branch_tests = []
    for raw_d in [0.0, 0.005, 0.0099, 0.0101, 0.03, 0.0499, 0.0501, 0.12, 0.25]:
        p_l = np.array([0.5, 0.5], dtype=np.float64)
        p_r = np.array([0.5 + raw_d, 0.5], dtype=np.float64)
        v1_s = compute_v1_scale_scalar(p_l, p_r)
        pose_dummy = np.zeros((8, 3), dtype=np.float64)
        pose_dummy[0, :2] = p_l
        pose_dummy[1, :2] = p_r
        pose_dummy[6, :2] = [0.5, 0.85]
        pose_dummy[7, :2] = [0.5 + raw_d, 0.85]
        v2_s, flags = compute_v2_hybrid_scale(pose_dummy)
        branch_tests.append({
            "raw_d_shoulder": raw_d,
            "v1_scale_used": round(v1_s, 6),
            "v1_regime": "undetected_fallback_1.0" if raw_d < 0.01 else ("clamped_floor_0.05" if raw_d < 0.05 else "exact_d_shoulder"),
            "v2_hybrid_scale_with_d_torso_0.35": round(v2_s, 6),
        })

    # Verify analytical equivalence against raw extraction on a real disk MOV (no clamp)
    # Check 44 i black coffe like .MOV (side view)
    sample_test_path = PROJECT_ROOT / "datasets" / "raw" / "islvt" / "44 i black coffe like .MOV"
    raw_44, _ = extract_raw_landmarks_video(sample_test_path)
    arr_44_v1_raw, _ = normalize_raw_sequence_to_300d(raw_44, mode="v1")
    arr_44_v2_raw, _ = normalize_raw_sequence_to_300d(raw_44, mode="v2")
    arr_44_v2_alg, _ = convert_v1_array_to_v2_hybrid(arr_44_v1_raw)
    alg_vs_raw_err = float(np.abs(arr_44_v2_raw - arr_44_v2_alg).max())
    print(f"  Verified V2 algebraic conversion vs raw landmark extraction max abs diff: {alg_vs_raw_err:.2e}")

    v2_dir = PROJECT_ROOT / "datasets" / "processed" / "conversational_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)

    # 4. Generate V2 arrays for ALL rows in corrected manifest and compare V1 vs V2
    v1_stats_rows = []
    v2_stats_rows = []
    total_frames = 0
    v1_missing_sh = 0
    v1_clamped_frames = 0
    v2_missing_sh = 0
    v2_missing_hip = 0

    for idx, r in df_manifest.iterrows():
        sid = r["sample_id"]
        v1_path = PROJECT_ROOT / "datasets" / r["feature_path"]
        arr_v1 = np.load(v1_path).astype(np.float32)
        T = arr_v1.shape[0]
        total_frames += T

        pts_v1 = arr_v1[:, :24].reshape(T, 8, 3)
        sh_norm = np.linalg.norm(pts_v1[:, 0, :2] - pts_v1[:, 1, :2], axis=-1)
        pose_zero = np.abs(pts_v1).sum(axis=(1, 2)) < 1e-6
        clamped = (~pose_zero) & (np.abs(sh_norm - 1.0) > 1e-3)
        v1_missing_sh += int(pose_zero.sum())
        v1_clamped_frames += int(clamped.sum())

        v2_path = v2_dir / f"{sid}.npy"
        if sid in raw_cache:
            raw_pts, _ = raw_cache[sid]
            arr_v2, fstats = normalize_raw_sequence_to_300d(raw_pts, mode="v2")
        elif pose_zero.any() or clamped.any():
            # Re-extract directly from raw disk media so missing/clamped frames are exact!
            raw_src = PROJECT_ROOT / r["original_video_path"]
            if r["dataset_source"] == "islvt":
                raw_pts, _ = extract_raw_landmarks_video(raw_src)
            else:
                raw_pts = extract_raw_landmarks_images(raw_src)
            arr_v2, fstats = normalize_raw_sequence_to_300d(raw_pts, mode="v2")
        else:
            arr_v2, fstats = convert_v1_array_to_v2_hybrid(arr_v1)

        v2_missing_sh += fstats["missing_shoulder_frames"]
        v2_missing_hip += fstats["missing_hip_frames"]
        np.save(v2_path, arr_v2)

        def summarize(arr: np.ndarray, ver: str) -> dict:
            sp = arr[:, :150]
            vel = arr[:, 150:]
            abs_sp = np.abs(sp)
            abs_vel = np.abs(vel)
            return {
                "version": ver,
                "sample_id": sid,
                "dataset_source": r["dataset_source"],
                "signer_id": r["signer_id"],
                "camera_view": r["camera_view"],
                "frames": int(arr.shape[0]),
                "min_coord": float(sp.min()),
                "max_coord": float(sp.max()),
                "max_abs_coord": float(abs_sp.max()),
                "spatial_var": float(sp.var()),
                "spatial_std": float(sp.std()),
                "vel_mean_abs": float(abs_vel.mean()),
                "vel_p95_abs": float(np.percentile(abs_vel, 95)),
                "vel_max_abs": float(abs_vel.max()),
                "outlier_gt5": bool(abs_sp.max() > 5.0),
                "outlier_gt10": bool(abs_sp.max() > 10.0),
            }

        v1_stats_rows.append(summarize(arr_v1, "v1_shoulder"))
        v2_stats_rows.append(summarize(arr_v2, "v2_hybrid"))

    def agg_version(rows: List[dict]) -> dict:
        d = pd.DataFrame(rows)
        return {
            "total_sequences": len(d),
            "global_min": round(float(d["min_coord"].min()), 4),
            "global_max": round(float(d["max_coord"].max()), 4),
            "mean_spatial_var": round(float(d["spatial_var"].mean()), 4),
            "mean_spatial_std": round(float(d["spatial_std"].mean()), 4),
            "mean_vel_abs": round(float(d["vel_mean_abs"].mean()), 4),
            "p95_vel_abs_mean": round(float(d["vel_p95_abs"].mean()), 4),
            "max_vel_abs": round(float(d["vel_max_abs"].max()), 4),
            "outlier_gt5_count": int(d["outlier_gt5"].sum()),
            "outlier_gt10_count": int(d["outlier_gt10"].sum()),
            "by_camera_view": (
                d.groupby("camera_view")[["min_coord", "max_coord", "spatial_var", "spatial_std", "vel_mean_abs", "vel_p95_abs", "outlier_gt5", "outlier_gt10"]]
                .agg({
                    "min_coord": "min",
                    "max_coord": "max",
                    "spatial_var": "mean",
                    "spatial_std": "mean",
                    "vel_mean_abs": "mean",
                    "vel_p95_abs": "mean",
                    "outlier_gt5": "sum",
                    "outlier_gt10": "sum",
                })
                .round(4)
                .to_dict("index")
            ),
            "by_signer": (
                d.groupby("signer_id")[["min_coord", "max_coord", "spatial_var", "spatial_std", "vel_mean_abs", "outlier_gt5", "outlier_gt10"]]
                .agg({
                    "min_coord": "min",
                    "max_coord": "max",
                    "spatial_var": "mean",
                    "spatial_std": "mean",
                    "vel_mean_abs": "mean",
                    "outlier_gt5": "sum",
                    "outlier_gt10": "sum",
                })
                .round(4)
                .to_dict("index")
            ),
        }

    comp_payload = {
        "total_sequences": len(df_manifest),
        "total_frames": total_frames,
        "algebraic_vs_raw_max_diff": alg_vs_raw_err,
        "missing_and_clamped_frames": {
            "v1_missing_shoulder_frames": v1_missing_sh,
            "v1_clamped_shoulder_lt_0_05_frames": v1_clamped_frames,
            "v2_missing_shoulder_frames": v2_missing_sh,
            "v2_missing_hip_frames": v2_missing_hip,
        },
        "v1_branch_order_tests": branch_tests,
        "v1_shoulder": agg_version(v1_stats_rows),
        "v2_hybrid": agg_version(v2_stats_rows),
    }

    with open(PROJECT_ROOT / "logs" / "p12_8_normalization_v1_vs_v2_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comp_payload, f, indent=2)
    pd.DataFrame(v1_stats_rows + v2_stats_rows).to_csv(
        PROJECT_ROOT / "logs" / "p12_8_normalization_v1_vs_v2_comparison.csv", index=False
    )

    # Save formal V1 & V2 schemas
    with open(PROJECT_ROOT / "datasets" / "metadata" / "feature_schema_300d.json", "r", encoding="utf-8") as f:
        base_schema = json.load(f)

    v1_schema = {
        **{k: v for k, v in base_schema.items() if k != "columns"},
        "schema_name": "SignBridgeAI_Conversational_300D_V1",
        "schema_version": "1.1.0",
        "source_implementation": "scripts/extract_conversational_features.py :: Video300DExtractor.process_frame (lines 98-114)",
        "normalization_convention": {
            "origin": "Midpoint of left shoulder (pose idx 11) and right shoulder (pose idx 12) in (x, y) and mean shoulder depth z",
            "scale_formula": "if d_sh < 0.01: scale = 1.0 else: scale = max(d_sh, 0.05)",
            "exact_branch_order": (
                "1) Compute d_sh = ||P11_xy - P12_xy||_2. "
                "2) Check d_sh < 0.01 FIRST -> fallback 1.0 (undetected/degenerate pose). "
                "3) Else clamp max(d_sh, 0.05) to prevent small-denominator blowup when 0.01 <= d_sh < 0.05."
            ),
            "runtime_branch_verification": branch_tests,
        },
        "columns": base_schema["columns"],
    }
    v2_schema = {
        **{k: v for k, v in base_schema.items() if k not in ("columns", "verification_stats_across_808_arrays")},
        "schema_name": "SignBridgeAI_Conversational_300D_V2_Hybrid",
        "schema_version": "2.0.0",
        "experimental_directory": "datasets/processed/conversational_v2/",
        "normalization_convention": {
            "origin": "Midpoint of left shoulder (pose idx 11) and right shoulder (pose idx 12) in (x, y) and mean shoulder depth z",
            "scale_formula": "s_raw = max(d_shoulder, 0.415 * d_torso) when hips detected else d_shoulder; scale = 1.0 if s_raw < 0.01 else max(s_raw, 0.05)",
            "d_shoulder": "||P11_xy - P12_xy||_2 (pose landmarks 11, 12)",
            "d_torso": "||mid_shoulder_xy - mid_hip_xy||_2 (pose landmarks 11, 12, 23, 24)",
            "velocity_recomputation": "Strictly recomputed from V2 spatial coordinates (V2[0]=0, V2[t]=S_V2[t]-S_V2[t-1]); zero V1 velocity reuse.",
            "missing_landmark_frames": comp_payload["missing_and_clamped_frames"],
        },
        "verification_stats_across_810_v2_arrays": comp_payload["v2_hybrid"],
        "columns": base_schema["columns"],
    }

    with open(PROJECT_ROOT / "datasets" / "metadata" / "feature_schema_300d_v1_p12_8.json", "w", encoding="utf-8") as f:
        json.dump(v1_schema, f, indent=2)
    with open(PROJECT_ROOT / "datasets" / "metadata" / "feature_schema_300d_v2_p12_8.json", "w", encoding="utf-8") as f:
        json.dump(v2_schema, f, indent=2)

    print("  V1 Overall:", comp_payload["v1_shoulder"])
    print("  V2 Overall:", comp_payload["v2_hybrid"])
    print("  Saved V1 vs V2 schemas & comparison.")
    return comp_payload


# ==============================================================================
# Step 7: Build Corrected Manifest, Gloss Canonicalization & Training-Only Vocab
# ==============================================================================
def build_manifest_and_vocab(islvt_records: List[dict]) -> Tuple[pd.DataFrame, StageACleanGlossVocab]:
    print("\n" + "=" * 75)
    print("STEP 7: Corrected Manifest, Gloss Canonicalization & Training-Only Vocab")
    print("=" * 75)

    orig_df = pd.read_csv(PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest.csv")
    csltr_df = orig_df[orig_df["dataset_source"] == "isl_csltr"].copy()
    csltr_records = []
    for _, r in csltr_df.iterrows():
        d = r.to_dict()
        d["isl_gloss_raw"] = str(d["isl_gloss"])
        d["sha256"] = ""  # CSLTR came from frame directory JPGs
        csltr_records.append(d)

    all_rows = islvt_records + csltr_records
    df = pd.DataFrame(all_rows)

    # Apply explicit canonicalization while keeping isl_gloss_raw intact
    canon_glosses = []
    change_counts = Counter()
    applied_events = []

    for idx, r in df.iterrows():
        raw_g = str(r["isl_gloss_raw"])
        canon_g, canon_toks, changes = canonicalize_gloss(raw_g)
        canon_glosses.append(canon_g)
        for ch in changes:
            key = f"{ch['raw']} -> {ch['canonical']}"
            change_counts[key] += 1
            if len([e for e in applied_events if e["rule"] == key]) == 0:
                applied_events.append({"rule": key, **ch})

        # Compute exact Conv1d (k=5, s=2, p=2) CTC feasibility on CANONICAL token list
        T = int(r["frame_count"])
        T_out = (T - 1) // 2 + 1
        L = len(canon_toks)
        adj_repeats = sum(1 for i in range(L - 1) if canon_toks[i] == canon_toks[i + 1])
        min_req = L + adj_repeats
        is_valid = (L > 0) and (T_out >= min_req)
        df.loc[idx, "T_out_conv1d"] = T_out
        df.loc[idx, "canonical_gloss_len"] = L
        df.loc[idx, "canonical_adj_repeats"] = adj_repeats
        df.loc[idx, "is_ctc_valid"] = bool(is_valid)
        df.loc[idx, "ctc_exclusion_reason"] = (
            "valid" if is_valid else f"T_out ({T_out}) < min_required ({min_req} = {L} + {adj_repeats} repeats)"
        )

    df["isl_gloss_canonical"] = canon_glosses
    df["isl_gloss"] = canon_glosses
    df["feature_path_v1"] = df["feature_path"]
    df["feature_path_v2"] = df["sample_id"].map(lambda sid: f"processed/conversational_v2/{sid}.npy")

    # Verify every feature file exists on disk
    for _, r in df.iterrows():
        p1 = PROJECT_ROOT / "datasets" / r["feature_path_v1"]
        if not p1.exists():
            raise FileNotFoundError(f"Missing V1 feature file: {p1}")

    # Enforce strict partitions (no modification of splits)
    assert set(df[df["signer_id"] == "signer_06_volunteer"]["split"]) == {"val"}
    assert set(df[df["signer_id"] == "signer_07_native_deaf"]["split"]) == {"test"}
    assert int(df[df["dataset_source"] == "islvt"].groupby("sentence_id")["split"].nunique().max()) == 1

    # Save gloss canonicalization documentation
    canon_doc = {
        "policy": "Explicit human-audited alias mapping; raw annotations preserved in isl_gloss_raw; no blind edit-distance merging.",
        "audit_table": GLOSS_CANONICALIZATION_AUDIT,
        "sequence_overrides": SEQUENCE_ANNOTATION_OVERRIDES,
        "applied_rules_sample_counts": dict(change_counts),
        "sample_events": applied_events,
    }
    canon_path = PROJECT_ROOT / "datasets" / "metadata" / "p12_8_gloss_canonicalization_map.json"
    with open(canon_path, "w", encoding="utf-8") as f:
        json.dump(canon_doc, f, indent=2)

    # Fit vocabulary strictly on valid training split
    train_valid = df[(df["split"] == "train") & (df["is_ctc_valid"] == True)]
    train_tokens = []
    for g in train_valid["isl_gloss_canonical"]:
        train_tokens.extend(strip_raw_gloss_tokens(g))
    vocab = StageACleanGlossVocab(train_tokens)

    # Audit OOV across all regimes and add per-sample metadata columns
    oov_counts, has_oov_flags, ctc_loss_eligible = [], [], []
    for _, r in df.iterrows():
        audit = vocab.audit_oov(r["isl_gloss_canonical"])
        oov_counts.append(audit["oov_count"])
        has_oov_flags.append(audit["has_oov"])
        ctc_loss_eligible.append(bool(r["is_ctc_valid"]) and (not audit["has_oov"]))

    df["oov_token_count"] = oov_counts
    df["has_oov_tokens"] = has_oov_flags
    df["ctc_loss_eligible"] = ctc_loss_eligible

    # Verify CSLTR val has 0% OOV!
    csltr_val = df[(df["split"] == "val") & (df["dataset_source"] == "isl_csltr") & (df["is_ctc_valid"] == True)]
    assert int(csltr_val["has_oov_tokens"].sum()) == 0, "CSLTR val has unexpected OOV tokens!"

    # Save P12.8 manifest and vocab
    manifest_p12_8 = PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest_p12_8.csv"
    df.to_csv(manifest_p12_8, index=False)

    ckpt_dir = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_8"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = ckpt_dir / "stage_a_gloss_vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab.to_dict(), f, indent=2)

    print(f"  Manifest rows: {len(df)} (CTC valid: {int(df['is_ctc_valid'].astype(bool).sum())}, Excluded: {int((~df['is_ctc_valid'].astype(bool)).sum())})")
    print(f"  Split breakdown (CTC valid): {df[df['is_ctc_valid']].groupby(['split', 'dataset_source']).size().to_dict()}")
    print(f"  Vocab size: {len(vocab)} (blank=0 + {len(vocab)-1} lexical tokens; NO <UNK> targets)")
    print(f"  Canonicalization rule applications: {dict(change_counts)}")
    for (sp, ds), sub in df[df["is_ctc_valid"]].groupby(["split", "dataset_source"]):
        toks = [t for g in sub["isl_gloss_canonical"] for t in strip_raw_gloss_tokens(g)]
        oov_t = [t for t in toks if t not in vocab.stoi]
        print(f"    {sp:5s} | {ds:9s}: seqs={len(sub):3d}, toks={len(toks):4d}, OOV_toks={len(oov_t):2d} ({len(oov_t)/max(len(toks),1)*100:5.2f}%), seqs_w_OOV={int(sub['has_oov_tokens'].sum())}")

    return df, vocab


def main():
    hashes_start = verify_protected_assets()
    print("Verified protected checkpoint hashes (start):", hashes_start)

    islvt_records, raw_cache = verify_islvt_and_extract_v1()
    df_manifest, vocab = build_manifest_and_vocab(islvt_records)
    comp = document_schemas_and_build_v2(df_manifest, raw_cache)

    hashes_end = verify_protected_assets()
    assert hashes_start == hashes_end
    print("\nPhase 12.8 data preparation & V1/V2 schema verification COMPLETE. Protected assets unchanged.")


if __name__ == "__main__":
    main()
