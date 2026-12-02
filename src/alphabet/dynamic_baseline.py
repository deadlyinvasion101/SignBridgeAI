"""Exploratory Trajectory-Based Dynamic Time Warping (DTW) Baseline for ISL Letters 'J' & 'Z'.

CRITICAL DATASET NOTICE:
Currently available dataset for dynamic gestures comprises:
- 4 'J' videos and 4 'Z' videos in training (Signers 1-4).
- 1 'J' video and 1 'Z' video in validation (Signer 5).
- 1 'J' video and 1 'Z' video in held-out test (Signer 6).
Total: 12 videos.
This baseline is strictly exploratory to establish initial trajectory feasibility.
It does NOT claim statistical production readiness.
"""

import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_WORKSPACE_ROOT = _PROJECT_ROOT.parent

for _p in [str(_WORKSPACE_ROOT), str(_PROJECT_ROOT), str(_HERE.parent)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .config import DynamicDTWConfig, PROJECT_ROOT
    from .labels import DYNAMIC_CLASSES, canonicalize_label
except (ImportError, ValueError):
    try:
        from src.alphabet.config import DynamicDTWConfig, PROJECT_ROOT
        from src.alphabet.labels import DYNAMIC_CLASSES, canonicalize_label
    except (ImportError, ValueError):
        from SignBridgeAI.src.alphabet.config import DynamicDTWConfig, PROJECT_ROOT
        from SignBridgeAI.src.alphabet.labels import DYNAMIC_CLASSES, canonicalize_label


def compute_frame_distance(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """Compute Euclidean distance between two 126-D landmark frames."""
    return float(np.linalg.norm(frame_a - frame_b))


def dynamic_time_warping_distance(
    seq_a: np.ndarray, seq_b: np.ndarray
) -> Tuple[float, List[Tuple[int, int]]]:
    """Compute exact Dynamic Time Warping (DTW) distance between two variable-length sequences.

    Args:
        seq_a: Array of shape (T_a, D)
        seq_b: Array of shape (T_b, D)

    Returns:
        Tuple of (normalized_dtw_distance, alignment_path)
    """
    T_a, D_a = seq_a.shape
    T_b, D_b = seq_b.shape
    if D_a != D_b:
        raise ValueError(f"Feature dimension mismatch: {D_a} vs {D_b}")

    if T_a == 0 or T_b == 0:
        return float("inf"), []

    # Compute pairwise frame-to-frame Euclidean distance matrix
    # Using efficient broadcasting: (T_a, 1, D) - (1, T_b, D)
    diff = seq_a[:, np.newaxis, :] - seq_b[np.newaxis, :, :]
    dist_matrix = np.linalg.norm(diff, axis=-1)  # Shape: (T_a, T_b)

    # Initialize DP cost matrix
    cost_matrix = np.full((T_a + 1, T_b + 1), float("inf"), dtype=np.float64)
    cost_matrix[0, 0] = 0.0

    for i in range(1, T_a + 1):
        for j in range(1, T_b + 1):
            cost = dist_matrix[i - 1, j - 1]
            cost_matrix[i, j] = cost + min(
                cost_matrix[i - 1, j],      # Insertion
                cost_matrix[i, j - 1],      # Deletion
                cost_matrix[i - 1, j - 1],  # Match
            )

    total_cost = float(cost_matrix[T_a, T_b])
    # Normalize by path length approximation (T_a + T_b)
    normalized_distance = total_cost / max(T_a + T_b, 1)

    # Backtrack alignment path
    path = []
    i, j = T_a, T_b
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        steps = [
            cost_matrix[i - 1, j - 1],
            cost_matrix[i - 1, j],
            cost_matrix[i, j - 1],
        ]
        best_step = int(np.argmin(steps))
        if best_step == 0:
            i -= 1
            j -= 1
        elif best_step == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()

    return normalized_distance, path


class DynamicTrajectoryClassifier:
    """1-Nearest Neighbor Dynamic Time Warping (DTW) Classifier for ISL Letters J and Z."""

    def __init__(self, config: Optional[DynamicDTWConfig] = None):
        self.config = config if config is not None else DynamicDTWConfig()
        self.templates: List[Dict[str, Any]] = []

    def fit_from_manifest(
        self,
        manifest_path: Union[str, Path] = None,
        base_dir: Union[str, Path] = None,
        split: str = "train",
    ):
        """Fit template gallery from training split dynamic videos."""
        b_dir = Path(base_dir) if base_dir else PROJECT_ROOT
        m_path = Path(manifest_path) if manifest_path else (b_dir / "datasets" / "metadata" / "manifest_alphabet_features.csv")

        self.templates = []
        with open(m_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("extraction_status") == "MISSING_RAW_FILE":
                    continue
                if row.get("modality") != "dynamic_video":
                    continue
                if row.get("dataset_split", "").lower() != split.lower():
                    continue

                label = canonicalize_label(row.get("canonical_label", ""))
                if label not in DYNAMIC_CLASSES:
                    continue

                feat_path = b_dir / row.get("processed_feature_path", "")
                mask_path = feat_path.parent / f"{feat_path.stem}_mask.npy"

                if not feat_path.exists() or not mask_path.exists():
                    continue

                feat = np.load(feat_path).astype(np.float32)
                mask = np.load(mask_path).astype(np.float32)

                self.templates.append({
                    "sample_id": row.get("sample_id", ""),
                    "signer_id": row.get("signer_id", ""),
                    "label": label,
                    "sequence": feat,
                    "mask": mask,
                    "frame_count": feat.shape[0],
                })

        return self

    def predict(self, sequence: np.ndarray) -> Tuple[str, float, Dict[str, Any]]:
        """Classify a test dynamic video sequence using 1-NN DTW distance.

        Returns:
            Tuple of (predicted_label, confidence, detailed_distances)
        """
        if not self.templates:
            raise ValueError("Template gallery is empty. Call fit_from_manifest() first.")

        best_label = None
        min_dist = float("inf")
        matched_template = None
        distances: List[Dict[str, Any]] = []

        for tmpl in self.templates:
            dist, _ = dynamic_time_warping_distance(sequence, tmpl["sequence"])
            distances.append({
                "template_id": tmpl["sample_id"],
                "signer_id": tmpl["signer_id"],
                "label": tmpl["label"],
                "distance": round(dist, 4),
            })
            if dist < min_dist:
                min_dist = dist
                best_label = tmpl["label"]
                matched_template = tmpl

        # Calculate a pseudo-confidence score in [0, 1]
        confidence = float(1.0 / (1.0 + min_dist))

        details = {
            "predicted_label": best_label,
            "min_distance": round(min_dist, 4),
            "confidence": round(confidence, 4),
            "matched_template_signer": matched_template["signer_id"] if matched_template else None,
            "all_distances": sorted(distances, key=lambda x: x["distance"]),
        }
        return best_label, confidence, details

    def evaluate_split(
        self,
        manifest_path: Union[str, Path] = None,
        base_dir: Union[str, Path] = None,
        split: str = "validation",
    ) -> Dict[str, Any]:
        """Evaluate DTW classifier on validation or held-out test split."""
        b_dir = Path(base_dir) if base_dir else PROJECT_ROOT
        m_path = Path(manifest_path) if manifest_path else (b_dir / "datasets" / "metadata" / "manifest_alphabet_features.csv")

        results = []
        correct = 0

        with open(m_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("extraction_status") == "MISSING_RAW_FILE":
                    continue
                if row.get("modality") != "dynamic_video":
                    continue
                if row.get("dataset_split", "").lower() != split.lower():
                    continue

                ground_truth = canonicalize_label(row.get("canonical_label", ""))
                if ground_truth not in DYNAMIC_CLASSES:
                    continue

                feat_path = b_dir / row.get("processed_feature_path", "")
                if not feat_path.exists():
                    continue

                seq = np.load(feat_path).astype(np.float32)
                pred, conf, details = self.predict(seq)
                is_correct = (pred == ground_truth)
                if is_correct:
                    correct += 1

                results.append({
                    "sample_id": row.get("sample_id", ""),
                    "signer_id": row.get("signer_id", ""),
                    "ground_truth": ground_truth,
                    "prediction": pred,
                    "confidence": conf,
                    "correct": is_correct,
                    "min_distance": details["min_distance"],
                })

        total = len(results)
        accuracy = float(correct / max(total, 1))

        return {
            "split": split,
            "total_samples": total,
            "correct_predictions": correct,
            "accuracy": round(accuracy, 4),
            "results": results,
            "exploratory_warning": "Sample size is extremely small (1 video per class). Results indicate initial trajectory feasibility, not generalized statistical certainty.",
        }
