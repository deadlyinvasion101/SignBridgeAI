"""SignBridge AI — Phase 2 Video & Image Upload Processing Pipeline.

Provides dedicated, defensive inference for Phase 2:
- Static handshape images (.jpg, .png)
- Static handshape video clips (.mp4, .mov) with multi-frame consensus
- Dynamic trajectory video clips (.mp4, .mov) for experimental J/Z DTW matching

Completely decoupled from Phase 1 108-D holistic word-sign pipeline.
"""

from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from .labels import (
    STATIC_CLASSES,
    DYNAMIC_CLASSES,
    static_index_to_label,
    is_unsupported_class,
    get_unsupported_reason,
)
from .predict import AlphabetPredictor, PredictionResult, DynamicPredictionResult
from ..features.extract_alphabet_features import AlphabetFeatureExtractor


def validate_image_file(
    file_path: Union[str, Path],
    max_size_mb: int = 20,
) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
    """Validate an uploaded image file container, dimensions, and readability."""
    path = Path(file_path)
    if not path.exists():
        return False, f"Image file not found at path: {path.name}", None

    suffix = path.suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg"):
        return (
            False,
            f"Unsupported image format '{suffix}'. Please upload a PNG, JPG, or JPEG file.",
            None,
        )

    file_size_bytes = path.stat().st_size
    max_bytes = max_size_mb * 1024 * 1024
    if file_size_bytes <= 0:
        return False, "Uploaded image file is empty (0 bytes).", None
    if file_size_bytes > max_bytes:
        file_size_mb = file_size_bytes / (1024 * 1024)
        return (
            False,
            f"File size ({file_size_mb:.1f} MB) exceeds maximum allowed limit of {max_size_mb} MB.",
            None,
        )

    bgr = cv2.imread(str(path))
    if bgr is None or bgr.size == 0:
        return False, "Image file could not be decoded or is corrupted.", None

    h, w, c = bgr.shape
    if h <= 0 or w <= 0:
        return False, "Image has invalid visual dimensions (0x0).", None

    metadata = {
        "file_name": path.name,
        "file_size_mb": round(file_size_bytes / (1024 * 1024), 2),
        "width": w,
        "height": h,
        "channels": c,
        "resolution": f"{w} × {h}",
        "format": suffix.upper().replace(".", ""),
    }
    return True, None, metadata


def process_alphabet_image(
    image_input: Union[str, Path, np.ndarray],
    predictor: Optional[AlphabetPredictor] = None,
    extractor: Optional[AlphabetFeatureExtractor] = None,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Process a static alphanumeric image (.jpg, .png) with defensive inference.

    Returns:
        Dict containing prediction status, label, score, top-3 candidates, and metadata.
    """
    t0 = time.perf_counter()

    pred = predictor if predictor is not None else AlphabetPredictor()
    ext = extractor if extractor is not None else AlphabetFeatureExtractor()

    # Extract 126-D landmarks + 2-D presence mask
    features, mask, meta = ext.extract_from_image(image_input)

    # Call defensive predictor
    pred_res: PredictionResult = pred.predict_static(
        features=features,
        presence_mask=mask,
        threshold=threshold,
    )

    t1 = time.perf_counter()
    latency_ms = round((t1 - t0) * 1000.0, 2)

    return {
        "status": pred_res.status,
        "label": pred_res.label,
        "score": round(pred_res.score, 4),
        "top3": [(lbl, round(sc, 4)) for lbl, sc in pred_res.top3],
        "is_valid": pred_res.is_valid,
        "is_confident": pred_res.is_confident,
        "hand_count": meta.get("hand_count", 0),
        "handedness": meta.get("handedness", "None"),
        "reason": pred_res.reason,
        "latency_ms": latency_ms,
        "image_shape": [meta.get("image_height", 0), meta.get("image_width", 0)],
        "features": features,
        "presence_mask": mask,
    }


def process_alphabet_video_static(
    video_path: Union[str, Path],
    predictor: Optional[AlphabetPredictor] = None,
    extractor: Optional[AlphabetFeatureExtractor] = None,
    sample_interval: int = 2,
    threshold: float = 0.50,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Dict[str, Any]:
    """Process an uploaded static alphabet/numeral video using multi-frame consensus.

    Extracts landmarks from sampled frames and aggregates predictions without
    relying on Phase 1 64-frame sequence resampling. Avoids duplicate counting
    by aggregating across valid detected frames.
    """
    t0 = time.perf_counter()
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video container: {vpath}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0

    if total_frames <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Video contains 0 readable frames or invalid dimensions.")

    pred = predictor if predictor is not None else AlphabetPredictor()
    ext = extractor if extractor is not None else AlphabetFeatureExtractor()

    frame_idx = 0
    sampled_count = 0
    usable_hand_frames = 0
    frame_predictions: List[PredictionResult] = []

    try:
        while True:
            ret, bgr = cap.read()
            if not ret or bgr is None:
                break

            if frame_idx % sample_interval == 0:
                sampled_count += 1
                feat, mask, meta = ext.extract_from_image(bgr)

                if mask.sum() > 0 and np.linalg.norm(feat) > 1e-6:
                    usable_hand_frames += 1
                    res = pred.predict_static(feat, mask, threshold=threshold)
                    if res.is_valid and res.label is not None:
                        frame_predictions.append(res)

                if progress_callback is not None and total_frames > 0:
                    p = min(0.95, (frame_idx + 1) / total_frames)
                    progress_callback(p)

            frame_idx += 1
    finally:
        cap.release()

    t1 = time.perf_counter()
    latency_ms = round((t1 - t0) * 1000.0, 2)

    # Consensus Aggregation
    if usable_hand_frames == 0 or len(frame_predictions) == 0:
        return {
            "status": "NO_HAND",
            "label": None,
            "score": 0.0,
            "top3": [],
            "is_valid": False,
            "is_confident": False,
            "reason": "No hands detected in any usable video frame.",
            "total_frames": total_frames,
            "sampled_frames": sampled_count,
            "usable_frames": usable_hand_frames,
            "fps": round(fps, 1),
            "latency_ms": latency_ms,
        }

    # Vote frequency and score sums
    label_counts: Dict[str, int] = {}
    label_scores: Dict[str, float] = {}

    for p in frame_predictions:
        lbl = p.label
        sc = p.score
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
        label_scores[lbl] = label_scores.get(lbl, 0.0) + sc

    # Sort candidates by combined vote weight (score sum)
    sorted_candidates = sorted(
        label_scores.items(), key=lambda item: item[1], reverse=True
    )

    top_label = sorted_candidates[0][0]
    winning_count = label_counts[top_label]
    avg_winning_score = label_scores[top_label] / winning_count

    # Build Top-3 aggregated candidates
    top3_aggregated: List[Tuple[str, float]] = []
    for lbl, score_sum in sorted_candidates[:3]:
        count = label_counts[lbl]
        avg_sc = score_sum / count
        top3_aggregated.append((lbl, round(avg_sc, 4)))

    is_confident = (avg_winning_score >= threshold)
    status = "SUCCESS" if is_confident else "LOW_CONFIDENCE"
    reason = None if is_confident else f"Consensus score {avg_winning_score:.2f} below threshold {threshold:.2f}."

    if progress_callback is not None:
        progress_callback(1.0)

    return {
        "status": status,
        "label": top_label,
        "score": round(avg_winning_score, 4),
        "top3": top3_aggregated,
        "is_valid": True,
        "is_confident": is_confident,
        "reason": reason,
        "total_frames": total_frames,
        "sampled_frames": sampled_count,
        "usable_frames": usable_hand_frames,
        "vote_count": winning_count,
        "vote_share": round(winning_count / len(frame_predictions), 4),
        "fps": round(fps, 1),
        "latency_ms": latency_ms,
    }


def process_alphabet_video_dynamic(
    video_path: Union[str, Path],
    predictor: Optional[AlphabetPredictor] = None,
    extractor: Optional[AlphabetFeatureExtractor] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Dict[str, Any]:
    """Process an uploaded dynamic video clip (J / Z) using DTW trajectory matching.

    Preserves exact temporal sequence order without flattening or forced 64-frame resampling.
    Requires manual user confirmation.
    """
    t0 = time.perf_counter()
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Dynamic video file not found: {vpath}")

    pred = predictor if predictor is not None else AlphabetPredictor()
    ext = extractor if extractor is not None else AlphabetFeatureExtractor()

    if progress_callback is not None:
        progress_callback(0.2)

    temporal_features, temporal_masks, meta = ext.extract_from_video(vpath)

    if progress_callback is not None:
        progress_callback(0.7)

    T = temporal_features.shape[0]
    if T < 3 or meta.get("detected_frames_count", 0) == 0:
        t1 = time.perf_counter()
        return {
            "status": "NO_HAND",
            "label": None,
            "score": 0.0,
            "min_distance": float("inf"),
            "matched_signer": None,
            "all_distances": [],
            "is_experimental": True,
            "requires_confirmation": True,
            "reason": "Insufficient hand movement or no hands detected in dynamic video.",
            "total_frames": meta.get("original_frame_count", 0),
            "extracted_frames": T,
            "detection_rate": meta.get("detection_rate", 0.0),
            "fps": meta.get("fps", 0.0),
            "latency_ms": round((t1 - t0) * 1000.0, 2),
        }

    dyn_res: DynamicPredictionResult = pred.predict_dynamic(temporal_features)

    if progress_callback is not None:
        progress_callback(1.0)

    t1 = time.perf_counter()
    latency_ms = round((t1 - t0) * 1000.0, 2)

    return {
        "status": dyn_res.status,
        "label": dyn_res.label,
        "score": round(dyn_res.score, 4),
        "min_distance": round(dyn_res.min_distance, 4),
        "matched_signer": dyn_res.matched_signer,
        "all_distances": dyn_res.all_distances,
        "is_experimental": True,
        "requires_confirmation": True,
        "reason": dyn_res.reason,
        "total_frames": meta.get("original_frame_count", 0),
        "extracted_frames": T,
        "detection_rate": meta.get("detection_rate", 0.0),
        "fps": meta.get("fps", 0.0),
        "latency_ms": latency_ms,
    }
