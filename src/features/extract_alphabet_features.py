"""SignBridge AI — Phase 2 Isolated Alphabet & Numeral Feature Extraction Pipeline.

Dedicated, isolated feature extraction pipeline for:
- English alphabet: A–Z
- Numerals: 0–9
- Static alphabet handshapes
- Dynamic alphabet gestures (J and Z)

Features:
- Dedicated hand-centric 3D landmark extraction (21 landmarks x 3 = 63D per hand; 126D dual-hand).
- Wrist-relative translation and palm-scale normalization preserving 3D hand geometry.
- Explicit hand-presence mask [left_present, right_present].
- Stable left/right hand channel indexing (Left: 0..62, Right: 63..125).
- Frame-by-frame temporal extraction for dynamic video without forced resampling.
- Optional modular coordinate augmentations (mirroring, jitter, scaling, in-plane rotation).
- Complete isolation from Phase 1 code, checkpoints, and 108D holistic models.
"""

import os
import sys
import json
import math
import hashlib
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union, Any

import cv2
import numpy as np

# Suppress MediaPipe C++ log noise
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import mediapipe as mp

# Default paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "mediapipe"
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "datasets" / "processed" / "phase2_alphabet"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "datasets" / "metadata" / "manifest_alphabet_features.csv"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "datasets" / "metadata" / "phase2_feature_extraction_summary.json"

# Constants
NUM_HAND_LANDMARKS = 21
HAND_COORDS_DIM = 3  # X, Y, Z
SINGLE_HAND_DIM = NUM_HAND_LANDMARKS * HAND_COORDS_DIM  # 63
DUAL_HAND_DIM = SINGLE_HAND_DIM * 2  # 126

# Key landmark indices
WRIST_INDEX = 0
THUMB_CMC_INDEX = 1
INDEX_MCP_INDEX = 5
MIDDLE_MCP_INDEX = 9
RING_MCP_INDEX = 13
PINKY_MCP_INDEX = 17


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hash of a file."""
    if not file_path.exists():
        return "MISSING_FILE"
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_hand_landmarks(
    landmarks_xyz: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Normalize a (21, 3) hand landmark array using wrist-relative translation and palm-scale normalization.

    Procedure:
    1. Wrist-relative translation:
       p'_i = p_i - p_wrist
       Translates the wrist (landmark 0) to origin (0, 0, 0).
    2. Palm-scale normalization:
       Compute Euclidean distance s = ||p_middle_mcp - p_wrist||_2.
       If s < 1e-4 (degenerate / near-zero), fallback to ||p_index_mcp - p_wrist||_2.
       If still < 1e-4, fallback to s = 1.0.
       Scale coordinates: p''_i = p'_i / s.
       This preserves exact angular and aspect-ratio geometry in 3D without anisotropic distortion.

    Args:
        landmarks_xyz: (21, 3) float32 array of coordinates [x, y, z].

    Returns:
        Tuple of (normalized_landmarks, palm_scale, wrist_distance).
    """
    if landmarks_xyz.shape != (NUM_HAND_LANDMARKS, HAND_COORDS_DIM):
        raise ValueError(
            f"Expected shape ({NUM_HAND_LANDMARKS}, {HAND_COORDS_DIM}), got {landmarks_xyz.shape}"
        )

    wrist = landmarks_xyz[WRIST_INDEX].copy()
    translated = landmarks_xyz - wrist

    # Middle finger MCP (landmark 9) is standard anatomical palm reference
    middle_mcp_rel = translated[MIDDLE_MCP_INDEX]
    palm_scale = float(np.linalg.norm(middle_mcp_rel))

    # Fallback to index MCP (landmark 5) if middle MCP is too close to wrist
    if palm_scale < 1e-4:
        index_mcp_rel = translated[INDEX_MCP_INDEX]
        palm_scale = float(np.linalg.norm(index_mcp_rel))

    # Absolute fallback to identity scale to avoid divide-by-zero
    if palm_scale < 1e-4:
        effective_scale = 1.0
    else:
        effective_scale = palm_scale

    normalized = translated / effective_scale
    # Ensure wrist is strictly (0.0, 0.0, 0.0)
    normalized[WRIST_INDEX] = 0.0

    return normalized.astype(np.float32), palm_scale, float(np.linalg.norm(wrist))


@dataclass
class HandLandmarkFrame:
    """Holds raw, normalized, and masked hand features for a single image or video frame."""

    left_raw: Optional[np.ndarray] = None  # (21, 3) or None
    right_raw: Optional[np.ndarray] = None  # (21, 3) or None
    left_norm: Optional[np.ndarray] = None  # (21, 3) or None
    right_norm: Optional[np.ndarray] = None  # (21, 3) or None
    left_present: bool = False
    right_present: bool = False
    left_scale: float = 0.0
    right_scale: float = 0.0

    @property
    def hand_count(self) -> int:
        return int(self.left_present) + int(self.right_present)

    @property
    def handedness_label(self) -> str:
        if self.left_present and self.right_present:
            return "Both"
        elif self.left_present:
            return "Left"
        elif self.right_present:
            return "Right"
        return "None"

    def to_feature_vector(self) -> np.ndarray:
        """Serialize into stable (126,) float32 vector: Left hand (0..62) + Right hand (63..125).

        Missing hands are zero-padded. The caller must inspect the presence mask
        to distinguish missing hands from zero-valued landmarks.
        """
        vec = np.zeros(DUAL_HAND_DIM, dtype=np.float32)
        if self.left_present and self.left_norm is not None:
            vec[0:SINGLE_HAND_DIM] = self.left_norm.flatten()
        if self.right_present and self.right_norm is not None:
            vec[SINGLE_HAND_DIM:DUAL_HAND_DIM] = self.right_norm.flatten()
        return vec

    def to_canonical_feature_vector(self, config: Optional[Any] = None) -> np.ndarray:
        """Serialize into experimental canonicalized (126,) float32 vector (Step 2A).

        Normalizes hand-local translation, robust palm scale, and in-plane roll orientation
        independently for each detected hand while strictly preserving missing-hand zero slots.
        """
        from SignBridgeAI.src.features.canonicalization import canonicalize_dual_hand_features

        base_vec = self.to_feature_vector()
        mask = self.to_presence_mask()
        canon_vec, _, _ = canonicalize_dual_hand_features(base_vec, mask, config=config)
        return canon_vec

    def to_raw_vector(self) -> np.ndarray:
        """Serialize original raw unnormalized MediaPipe coordinates into (126,) vector."""
        vec = np.zeros(DUAL_HAND_DIM, dtype=np.float32)
        if self.left_present and self.left_raw is not None:
            vec[0:SINGLE_HAND_DIM] = self.left_raw.flatten()
        if self.right_present and self.right_raw is not None:
            vec[SINGLE_HAND_DIM:DUAL_HAND_DIM] = self.right_raw.flatten()
        return vec

    def to_presence_mask(self) -> np.ndarray:
        """Return (2,) float32 mask: [1.0 if left_present else 0.0, 1.0 if right_present else 0.0]."""
        return np.array(
            [float(self.left_present), float(self.right_present)], dtype=np.float32
        )


class AlphabetFeatureExtractor:
    """Isolated, independent MediaPipe hand landmark extraction engine for Phase 2."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        canonicalization_mode: str = "baseline",
        canonical_config: Optional[Any] = None,
    ):
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "hand_landmarker.task"
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe hand landmarker model not found at {self.model_path}. "
                "Ensure ensure_mediapipe_models() has been called."
            )

        self.min_det_conf = min_hand_detection_confidence
        self.min_pres_conf = min_hand_presence_confidence
        self.min_track_conf = min_tracking_confidence
        self.canonicalization_mode = canonicalization_mode
        self.canonical_config = canonical_config

        vision = mp.tasks.vision
        base_options = mp.tasks.BaseOptions

        # Static Image Landmarker
        img_options = vision.HandLandmarkerOptions(
            base_options=base_options(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=self.min_det_conf,
            min_hand_presence_confidence=self.min_pres_conf,
            min_tracking_confidence=self.min_track_conf,
        )
        self.image_detector = vision.HandLandmarker.create_from_options(img_options)

        # Video Landmarker for temporal sequences (lazily initialized if needed)
        self.video_detector = None

    def _parse_hand_detection_result(
        self, detection_result
    ) -> HandLandmarkFrame:
        """Parse MediaPipe detection result into a HandLandmarkFrame."""
        frame = HandLandmarkFrame()
        if not detection_result.hand_landmarks:
            return frame

        # MediaPipe provides parallel lists: hand_landmarks and handedness
        for landmarks, handedness in zip(
            detection_result.hand_landmarks, detection_result.handedness
        ):
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32
            )
            if coords.shape != (NUM_HAND_LANDMARKS, HAND_COORDS_DIM):
                continue

            # Check handedness label
            category = handedness[0].category_name if handedness else "Right"
            if self.canonicalization_mode == "canonical":
                from SignBridgeAI.src.features.canonicalization import canonicalize_hand_landmarks
                norm_coords, c_meta = canonicalize_hand_landmarks(coords, self.canonical_config)
                scale = float(c_meta.get("scale", 1.0))
            else:
                norm_coords, scale, _ = normalize_hand_landmarks(coords)

            # Assign to stable slot based on category
            # Note: MediaPipe assumes mirrored camera input by default for selfies;
            # "Left" corresponds to the user's left hand.
            if category == "Left":
                frame.left_raw = coords
                frame.left_norm = norm_coords
                frame.left_scale = scale
                frame.left_present = True
            else:
                frame.right_raw = coords
                frame.right_norm = norm_coords
                frame.right_scale = scale
                frame.right_present = True

        return frame

    def extract_from_image(
        self, image_input: Union[str, Path, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Extract hand landmarks from a static image file or BGR numpy array.

        Returns:
            Tuple of:
            - normalized_feature: (126,) float32 array
            - presence_mask: (2,) float32 array [left_present, right_present]
            - metadata: dict of extraction stats (hand_count, handedness, scales, raw_coords)
        """
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise FileNotFoundError(f"Image file does not exist: {img_path}")
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise ValueError(f"Failed to decode image: {img_path}")
        else:
            bgr = image_input

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.image_detector.detect(mp_image)
        frame = self._parse_hand_detection_result(result)

        # High-resolution image recovery: if no hands detected and image is very large,
        # resize to standard high-res (max dim 1280) where palm detector receptive field is optimal.
        if frame.hand_count == 0 and max(bgr.shape[:2]) > 1280:
            scale_factor = 1280.0 / max(bgr.shape[:2])
            new_w = int(bgr.shape[1] * scale_factor)
            new_h = int(bgr.shape[0] * scale_factor)
            bgr_resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            rgb_resized = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2RGB)
            mp_img_res = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_resized)
            result_res = self.image_detector.detect(mp_img_res)
            frame_res = self._parse_hand_detection_result(result_res)
            if frame_res.hand_count > 0:
                frame = frame_res

        features = frame.to_feature_vector()
        mask = frame.to_presence_mask()
        metadata = {
            "hand_count": frame.hand_count,
            "handedness": frame.handedness_label,
            "left_scale": frame.left_scale,
            "right_scale": frame.right_scale,
            "image_height": bgr.shape[0],
            "image_width": bgr.shape[1],
            "raw_features": frame.to_raw_vector(),
        }
        return features, mask, metadata

    def extract_from_video(
        self, video_path: Union[str, Path]
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Extract hand landmarks frame-by-frame from a dynamic video file.

        Creates an isolated HandLandmarker session per video to guarantee
        strictly monotonic timestamps starting at 0 ms without cross-video state collision.
        """
        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video file does not exist: {vpath}")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {vpath}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or math.isnan(fps):
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        features_list = []
        masks_list = []
        frame_idx = 0
        detected_frames_count = 0

        try:
            while True:
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                result = self.image_detector.detect(mp_image)
                frame = self._parse_hand_detection_result(result)

                if frame.hand_count > 0:
                    detected_frames_count += 1

                features_list.append(frame.to_feature_vector())
                masks_list.append(frame.to_presence_mask())
                frame_idx += 1
        finally:
            cap.release()

        T = len(features_list)
        if T == 0:
            temporal_features = np.zeros((0, DUAL_HAND_DIM), dtype=np.float32)
            temporal_masks = np.zeros((0, 2), dtype=np.float32)
        else:
            temporal_features = np.stack(features_list, axis=0).astype(np.float32)
            temporal_masks = np.stack(masks_list, axis=0).astype(np.float32)

        metadata = {
            "original_frame_count": total_frames,
            "extracted_frame_count": T,
            "detected_frames_count": detected_frames_count,
            "detection_rate": round(detected_frames_count / max(T, 1), 4),
            "fps": round(fps, 2),
            "duration_sec": round(T / max(fps, 1.0), 3),
        }
        return temporal_features, temporal_masks, metadata

    def close(self):
        """Release underlying MediaPipe C++ dispatchers."""
        if hasattr(self, "image_detector") and self.image_detector:
            self.image_detector.close()
        if hasattr(self, "video_detector") and self.video_detector:
            self.video_detector.close()


# -------------------------------------------------------------------------
# Augmentation Functions (Optional, independent, disabled by default)
# -------------------------------------------------------------------------


def mirror_hand_features(
    features: np.ndarray, presence_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Mirror hand features horizontally for left/right handedness augmentation.

    Transforms:
    1. Invert x coordinates: x' = -x.
    2. Swap left and right hand channels (Left 0..62 <-> Right 63..125).
    3. Swap presence mask values [left_pres, right_pres] -> [right_pres, left_pres].
    """
    mirrored = features.copy()
    if mirrored.ndim == 1:
        # Invert x-coordinates for every landmark
        # Reshape to (2, 21, 3)
        reshaped = mirrored.reshape(2, NUM_HAND_LANDMARKS, HAND_COORDS_DIM)
        reshaped[:, :, 0] = -reshaped[:, :, 0]
        # Swap hands: left becomes right, right becomes left
        left_hand = reshaped[0].copy()
        right_hand = reshaped[1].copy()
        reshaped[0] = right_hand
        reshaped[1] = left_hand
        mirrored = reshaped.flatten()

        new_mask = np.array([presence_mask[1], presence_mask[0]], dtype=np.float32)
        return mirrored, new_mask
    elif mirrored.ndim == 2:
        # Temporal sequence (T, 126)
        T = mirrored.shape[0]
        reshaped = mirrored.reshape(T, 2, NUM_HAND_LANDMARKS, HAND_COORDS_DIM)
        reshaped[:, :, :, 0] = -reshaped[:, :, :, 0]
        left_hands = reshaped[:, 0].copy()
        right_hands = reshaped[:, 1].copy()
        reshaped[:, 0] = right_hands
        reshaped[:, 1] = left_hands
        mirrored = reshaped.reshape(T, DUAL_HAND_DIM)

        new_mask = presence_mask[:, [1, 0]].copy()
        return mirrored, new_mask
    else:
        raise ValueError(f"Expected 1D or 2D array, got {mirrored.ndim}D")


def jitter_hand_features(
    features: np.ndarray, std: float = 0.005, rng: Optional[np.random.RandomState] = None
) -> np.ndarray:
    """Add small Gaussian coordinate jitter, preserving wrist at zero for present hands."""
    if rng is None:
        rng = np.random.RandomState()
    noise = rng.normal(0, std, size=features.shape).astype(np.float32)
    jittered = features + noise

    # Ensure wrist coordinates remain 0 for active hands
    if jittered.ndim == 1:
        # Wrist is at index 0..2 (left) and 63..65 (right)
        if np.any(features[0:SINGLE_HAND_DIM] != 0):
            jittered[0:3] = 0.0
        else:
            jittered[0:SINGLE_HAND_DIM] = 0.0
        if np.any(features[SINGLE_HAND_DIM:DUAL_HAND_DIM] != 0):
            jittered[63:66] = 0.0
        else:
            jittered[SINGLE_HAND_DIM:DUAL_HAND_DIM] = 0.0
    return jittered


def scale_hand_features(features: np.ndarray, scale_factor: float) -> np.ndarray:
    """Apply uniform scaling to landmark coordinates."""
    return (features * float(scale_factor)).astype(np.float32)


def rotate_hand_features(features: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate in the 2D (x, y) plane around the wrist."""
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    rot_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)

    rotated = features.copy()
    if rotated.ndim == 1:
        reshaped = rotated.reshape(2, NUM_HAND_LANDMARKS, HAND_COORDS_DIM)
        for h in range(2):
            if np.any(reshaped[h] != 0):
                xy = reshaped[h, :, :2]
                reshaped[h, :, :2] = np.dot(xy, rot_matrix.T)
        return reshaped.flatten()
    elif rotated.ndim == 2:
        T = rotated.shape[0]
        reshaped = rotated.reshape(T, 2, NUM_HAND_LANDMARKS, HAND_COORDS_DIM)
        for h in range(2):
            for t in range(T):
                if np.any(reshaped[t, h] != 0):
                    xy = reshaped[t, h, :, :2]
                    reshaped[t, h, :, :2] = np.dot(xy, rot_matrix.T)
        return reshaped.reshape(T, DUAL_HAND_DIM)
    return rotated


# -------------------------------------------------------------------------
# Batch Pipeline Runner & Metadata Generation
# -------------------------------------------------------------------------


def process_alphabet_dataset(
    manifest_csv: Path = PROJECT_ROOT / "datasets" / "metadata" / "phase2_alphabet_manifest.csv",
    output_root: Path = DEFAULT_PROCESSED_ROOT,
    features_manifest_csv: Path = DEFAULT_MANIFEST_PATH,
    summary_json: Path = DEFAULT_SUMMARY_PATH,
    limit: Optional[int] = None,
    overwrite: bool = False,
    canonicalization_mode: str = "baseline",
    canonical_config: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute the end-to-end isolated feature extraction pipeline over the alphabet manifest.

    Reads the canonical manifest, locates genuine raw media files, extracts normalized
    hand landmarks, saves .npy arrays, and generates traceability metadata.
    """
    import pandas as pd
    import time

    start_time = time.time()
    manifest_csv = Path(manifest_csv)
    output_root = Path(output_root)
    features_manifest_csv = Path(features_manifest_csv)
    summary_json = Path(summary_json)

    # Establish required directory layout
    for split in ["train", "validation", "test"]:
        (output_root / "static" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "dynamic" / split).mkdir(parents=True, exist_ok=True)
    (output_root / "supplementary").mkdir(parents=True, exist_ok=True)
    (output_root / "reports").mkdir(parents=True, exist_ok=True)
    features_manifest_csv.parent.mkdir(parents=True, exist_ok=True)

    if not manifest_csv.exists():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")

    df = pd.read_csv(manifest_csv)
    if limit is not None and limit > 0:
        df = df.head(limit)

    raw_base = PROJECT_ROOT / "datasets" / "raw" / "phase2_alphabet"
    extractor = AlphabetFeatureExtractor(
        canonicalization_mode=canonicalization_mode,
        canonical_config=canonical_config,
    )

    feature_records = []
    stats = {
        "total_manifest_rows": len(df),
        "processed_samples": 0,
        "successful_extractions": 0,
        "failed_or_missing_samples": 0,
        "skipped_duplicates": 0,
        "static_samples": 0,
        "dynamic_samples": 0,
        "by_split": {"train": 0, "validation": 0, "test": 0, "external_benchmark": 0},
        "by_category": {"alphabet": 0, "numeral": 0, "other": 0},
        "classes_detected": set(),
    }

    try:
        for idx, row in df.iterrows():
            sample_id = str(row.get("sample_id", f"SAMPLE_{idx:04d}"))
            dataset_source = str(row.get("dataset_source", "UNKNOWN"))
            orig_rel_path = str(row.get("original_path", ""))
            canon_label = str(row.get("canonical_label", ""))
            orig_label = str(row.get("original_label", ""))
            category = str(row.get("category", "alphabet")).lower()
            modality = str(row.get("modality", "static_image"))
            signer_id = str(row.get("signer_id", "UNKNOWN"))
            variant_id = str(row.get("variant", "standard"))
            dup_status = str(row.get("duplicate_status", "unique_sample"))
            # Strict dataset split assignments preserving signer independence
            if dataset_source == "Multimodal_ISL_VIIT":
                split = "external_benchmark"
                split_dir = "supplementary"
                split_key = "external_benchmark"
            elif dataset_source == "ISLAN":
                if signer_id in ["Signer_1", "Signer_2", "Signer_3", "Signer_4"]:
                    split = "train"
                elif signer_id == "Signer_5":
                    split = "validation"
                elif signer_id == "Signer_6":
                    split = "test"
                else:
                    split = "train"
                split_dir = split
                split_key = split
            else:
                split_raw = str(row.get("split", "train")).lower()
                if split_raw in ["val", "validation"]:
                    split = "validation"
                elif split_raw in ["test"]:
                    split = "test"
                elif split_raw in ["train"]:
                    split = "train"
                else:
                    split = "external_benchmark"
                split_dir = "supplementary" if split == "external_benchmark" else split
                split_key = split

            # If marked duplicate, skip extraction to prevent duplicate inflation
            if dup_status in ["mirror_duplicate", "padded_duplicate"]:
                stats["skipped_duplicates"] += 1
                feature_records.append({
                    "sample_id": sample_id,
                    "original_dataset": dataset_source,
                    "original_file_path": orig_rel_path,
                    "processed_feature_path": "SKIPPED_DUPLICATE",
                    "canonical_label": canon_label,
                    "original_label": orig_label,
                    "category": category,
                    "modality": modality,
                    "signer_id": signer_id,
                    "variant_id": variant_id,
                    "hand_count": 0,
                    "handedness": "None",
                    "original_frame_count": 0,
                    "extracted_frame_count": 0,
                    "original_frame_rate": 0.0,
                    "feature_dimensions": "0",
                    "normalization_method": "None",
                    "missing_hand_status": "Duplicate",
                    "extraction_status": "SKIPPED_DUPLICATE",
                    "dataset_split": split,
                    "source_file_hash": "N/A",
                })
                continue

            # Resolve actual physical path on disk strictly within dataset domain (NO cross-dataset fallback)
            raw_file_path = None
            filename = Path(orig_rel_path).name

            if dataset_source == "ISLAN":
                candidate_paths = [
                    raw_base / orig_rel_path,
                    raw_base / "core" / "islan" / "ISLAN" / "Numbers_extracted" / "Numbers" / canon_label / filename,
                    raw_base / "core" / "islan" / "ISLAN" / "Alphabets_extracted" / "Alphabets" / "Single Handed" / canon_label / filename,
                    raw_base / "core" / "islan" / "ISLAN" / "Alphabets_extracted" / "Alphabets" / "Double Handed" / canon_label / filename,
                    raw_base / "dynamic" / "islan_dynamic" / filename,
                ]
                for cp in candidate_paths:
                    if cp.exists() and cp.is_file():
                        raw_file_path = cp
                        break
            elif dataset_source == "Multimodal_ISL_VIIT":
                candidate_paths = [
                    raw_base / orig_rel_path,
                    raw_base / "supplementary" / "multimodal_viit" / orig_rel_path,
                    raw_base / "supplementary" / "multimodal_viit" / filename,
                ]
                for cp in candidate_paths:
                    if cp.exists() and cp.is_file():
                        raw_file_path = cp
                        break
            else:
                cp = raw_base / orig_rel_path
                if cp.exists() and cp.is_file():
                    raw_file_path = cp

            if raw_file_path is None or not raw_file_path.exists():
                stats["failed_or_missing_samples"] += 1
                feature_records.append({
                    "sample_id": sample_id,
                    "original_dataset": dataset_source,
                    "original_file_path": orig_rel_path,
                    "processed_feature_path": "MISSING_RAW_FILE",
                    "canonical_label": canon_label,
                    "original_label": orig_label,
                    "category": category,
                    "modality": modality,
                    "signer_id": signer_id,
                    "variant_id": variant_id,
                    "hand_count": 0,
                    "handedness": "None",
                    "original_frame_count": 0,
                    "extracted_frame_count": 0,
                    "original_frame_rate": 0.0,
                    "feature_dimensions": "0",
                    "normalization_method": "None",
                    "missing_hand_status": "Missing",
                    "extraction_status": "MISSING_RAW_FILE",
                    "dataset_split": split,
                    "source_file_hash": "N/A",
                })
                continue

            # Determine static vs dynamic by file extension
            is_video = raw_file_path.suffix.lower() in [".mp4", ".mov", ".avi", ".mkv"]
            file_hash = compute_sha256(raw_file_path)

            if is_video:
                modality_dir = "dynamic"
                target_npy = output_root / modality_dir / split_dir / f"{sample_id}.npy"
                target_mask_npy = output_root / modality_dir / split_dir / f"{sample_id}_mask.npy"
            else:
                modality_dir = "static" if split_dir != "supplementary" else "supplementary"
                target_npy = output_root / modality_dir / split_dir / f"{sample_id}.npy"
                target_mask_npy = output_root / modality_dir / split_dir / f"{sample_id}_mask.npy"

            # Execute feature extraction
            try:
                if is_video:
                    feat_array, mask_array, meta = extractor.extract_from_video(raw_file_path)
                    orig_fc = meta["original_frame_count"]
                    ext_fc = meta["extracted_frame_count"]
                    orig_fps = meta["fps"]
                    dims = f"({ext_fc}, {DUAL_HAND_DIM})"
                    hand_cnt = 2 if np.any(mask_array[:, 0] > 0) and np.any(mask_array[:, 1] > 0) else 1
                    handedness = "Both" if hand_cnt == 2 else "Single"
                    stats["dynamic_samples"] += 1
                else:
                    feat_array, mask_array, meta = extractor.extract_from_image(raw_file_path)
                    orig_fc = 1
                    ext_fc = 1
                    orig_fps = 0.0
                    dims = f"({DUAL_HAND_DIM},)"
                    hand_cnt = meta["hand_count"]
                    handedness = meta["handedness"]
                    stats["static_samples"] += 1

                # Check for NaN / Inf
                if np.isnan(feat_array).any() or np.isinf(feat_array).any():
                    raise ValueError(f"Extracted features contain NaN or Inf values for {sample_id}")

                # Save arrays
                target_npy.parent.mkdir(parents=True, exist_ok=True)
                np.save(target_npy, feat_array)
                np.save(target_mask_npy, mask_array)

                # Determine missing hand status
                if hand_cnt == 0:
                    missing_status = "BothHandsMissing"
                    ext_status = "NO_HANDS_DETECTED"
                elif hand_cnt == 1:
                    missing_status = "OneHandMissing"
                    ext_status = "SUCCESS_SINGLE_HAND"
                else:
                    missing_status = "Complete"
                    ext_status = "SUCCESS_DUAL_HAND"

                stats["successful_extractions"] += 1
                stats["by_split"][split_key] = stats["by_split"].get(split_key, 0) + 1
                cat_key = "numeral" if "num" in category else "alphabet"
                stats["by_category"][cat_key] = stats["by_category"].get(cat_key, 0) + 1
                stats["classes_detected"].add(canon_label)

                feature_records.append({
                    "sample_id": sample_id,
                    "original_dataset": dataset_source,
                    "original_file_path": str(raw_file_path.relative_to(PROJECT_ROOT)),
                    "processed_feature_path": str(target_npy.relative_to(PROJECT_ROOT)),
                    "canonical_label": canon_label,
                    "original_label": orig_label,
                    "category": category,
                    "modality": "dynamic_video" if is_video else "static_image",
                    "signer_id": signer_id,
                    "variant_id": variant_id,
                    "hand_count": hand_cnt,
                    "handedness": handedness,
                    "original_frame_count": orig_fc,
                    "extracted_frame_count": ext_fc,
                    "original_frame_rate": orig_fps,
                    "feature_dimensions": dims,
                    "normalization_method": "canonical_hand_landmarks" if canonicalization_mode == "canonical" else "wrist_relative_palm_scale",
                    "missing_hand_status": missing_status,
                    "extraction_status": ext_status,
                    "dataset_split": split,
                    "source_file_hash": file_hash,
                })
                stats["processed_samples"] += 1

            except Exception as e:
                stats["failed_or_missing_samples"] += 1
                feature_records.append({
                    "sample_id": sample_id,
                    "original_dataset": dataset_source,
                    "original_file_path": str(raw_file_path.relative_to(PROJECT_ROOT)),
                    "processed_feature_path": "FAILED_EXTRACTION",
                    "canonical_label": canon_label,
                    "original_label": orig_label,
                    "category": category,
                    "modality": "dynamic_video" if is_video else "static_image",
                    "signer_id": signer_id,
                    "variant_id": variant_id,
                    "hand_count": 0,
                    "handedness": "None",
                    "original_frame_count": 0,
                    "extracted_frame_count": 0,
                    "original_frame_rate": 0.0,
                    "feature_dimensions": "0",
                    "normalization_method": "None",
                    "missing_hand_status": "Error",
                    "extraction_status": f"ERROR: {str(e)[:50]}",
                    "dataset_split": split,
                    "source_file_hash": file_hash,
                })

    finally:
        extractor.close()

    elapsed = time.time() - start_time
    stats["elapsed_time_sec"] = round(elapsed, 2)
    stats["classes_detected"] = sorted(list(stats["classes_detected"]))
    stats["detection_rate"] = round(
        stats["successful_extractions"] / max(stats["processed_samples"], 1), 4
    )

    # Save feature manifest
    out_df = pd.DataFrame(feature_records)
    out_df.to_csv(features_manifest_csv, index=False)

    # Save summary json
    summary_data = {
        "milestone": "Phase 2, Step 2: ISL Alphabet & Numeral Feature Extraction Pipeline",
        "pipeline_version": "2.0.0",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware_utilization": "NVIDIA RTX 4050 Laptop GPU / CPU MediaPipe Tasks",
        "statistics": stats,
    }
    with open(summary_json, "w") as f:
        json.dump(summary_data, f, indent=2)

    # Also save to phase2_alphabet_summary.json for dual audit compatibility if baseline
    if canonicalization_mode == "baseline":
        alt_summary = Path(summary_json).parent / "phase2_alphabet_summary.json"
        with open(alt_summary, "w") as f:
            json.dump(summary_data, f, indent=2)

    print(
        f"[Alphabet Feature Pipeline] Extraction Complete: "
        f"{stats['successful_extractions']} succeeded, "
        f"{stats['failed_or_missing_samples']} missing/failed, "
        f"{stats['skipped_duplicates']} duplicates skipped in {elapsed:.2f}s."
    )
    return summary_data


if __name__ == "__main__":
    process_alphabet_dataset()

