"""SignBridge AI — Continuous Feature Extractor.

Extracts upper-body pose (8 landmarks: shoulders, elbows, wrists, hips) and hand landmarks
(21 left, 21 right), strictly excluding the nose and all facial mesh points.
Computes 150 spatial coordinates (50 landmarks x 3D) and 150 temporal velocity deltas,
yielding a standardized 300-dimensional feature vector per frame.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from pose_format import Pose

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig


class ContinuousFeatureExtractor:
    """Feature extractor strictly operating on hands and 8 upper-body landmarks (zero face, zero nose)."""

    def __init__(self, config: Optional[ContinuousTranslationConfig] = None):
        self.config = config or ContinuousTranslationConfig()

        # Component landmark offsets in standard MediaPipe Holistic .pose files:
        # Header has:
        #   Component 0: POSE_LANDMARKS (33 points)
        #   Component 1: FACE_LANDMARKS (468 points) -> STRICTLY EXCLUDED
        #   Component 2: LEFT_HAND_LANDMARKS (21 points)
        #   Component 3: RIGHT_HAND_LANDMARKS (21 points)
        self.pose_offset = 0
        self.face_offset = 33
        self.left_hand_offset = 501
        self.right_hand_offset = 522

        # 8 Upper-body pose points (NOSE IS REMOVED):
        # 11: left shoulder, 12: right shoulder,
        # 13: left elbow, 14: right elbow,
        # 15: left wrist, 16: right wrist,
        # 23: left hip, 24: right hip
        self.upper_body_indices = [
            self.pose_offset + idx for idx in self.config.upper_body_pose_indices
        ]
        self.left_hand_indices = list(range(self.left_hand_offset, self.left_hand_offset + 21))
        self.right_hand_indices = list(range(self.right_hand_offset, self.right_hand_offset + 21))

        # Selected landmark indices list (total 8 + 21 + 21 = 50 points)
        self.selected_indices = (
            self.upper_body_indices + self.left_hand_indices + self.right_hand_indices
        )

    def extract_from_pose_file(self, pose_file_path: Union[str, Path]) -> Optional[np.ndarray]:
        """Load .pose file, extract hands + 8 upper body landmarks, compute motion deltas, normalize."""
        path = Path(pose_file_path)
        if not path.exists():
            return None

        try:
            with open(path, "rb") as f:
                pose = Pose.read(f.read())
        except Exception:
            return None

        # pose.body.data shape: [frames, people, points, dims]
        raw_data = pose.body.data
        if raw_data.shape[0] == 0:
            return None

        # Take person 0: [frames, 543, 3]
        person_data = raw_data[:, 0, :, :3].copy()
        if hasattr(person_data, "numpy"):
            person_data = person_data.numpy()
        else:
            person_data = np.asarray(person_data, dtype=np.float32)

        # Extract only selected hands + upper body points: [frames, 50, 3]
        selected_pts = person_data[:, self.selected_indices, :]

        # Normalize relative to shoulders:
        # In selected_pts, index 0 is Left Shoulder (11) and index 1 is Right Shoulder (12)
        l_shoulder = selected_pts[:, 0, :2]
        r_shoulder = selected_pts[:, 1, :2]
        shoulder_dist = np.linalg.norm(l_shoulder - r_shoulder, axis=-1, keepdims=True)
        # Robust shoulder scale: clamp minimum shoulder width to 0.05 to prevent division explosion
        # If shoulders are completely undetected (< 0.01), use default reference scale 1.0
        shoulder_dist = np.where(shoulder_dist < 0.01, 1.0, np.maximum(shoulder_dist, 0.05))
        torso_center = (l_shoulder + r_shoulder) / 2.0  # [frames, 2]

        # Center xy at torso midpoint and scale by shoulder distance
        norm_pts = selected_pts.copy()
        norm_pts[:, :, :2] = (norm_pts[:, :, :2] - torso_center[:, None, :]) / shoulder_dist[:, None, :]

        # Normalize z relative to shoulder distance and depth baseline
        shoulder_depth = selected_pts[:, 0:2, 2].mean(axis=-1, keepdims=True)
        norm_pts[:, :, 2] = (norm_pts[:, :, 2] - shoulder_depth) / shoulder_dist

        # Flatten spatial coordinates: [frames, 50 * 3 = 150]
        num_frames = norm_pts.shape[0]
        spatial_feats = norm_pts.reshape(num_frames, -1)

        if not self.config.include_motion_deltas:
            return spatial_feats.astype(np.float32)

        # Compute temporal velocity / motion deltas: delta[t] = P[t] - P[t-1]
        motion_deltas = np.zeros_like(spatial_feats)
        if num_frames > 1:
            motion_deltas[1:] = spatial_feats[1:] - spatial_feats[:-1]

        # Concatenate: [frames, 150 + 150 = 300]
        final_feats = np.concatenate([spatial_feats, motion_deltas], axis=-1)
        return final_feats.astype(np.float32)

    def extract_from_live_landmarks(
        self,
        pose_landmarks: Optional[List[Dict[str, float]]],
        left_hand_landmarks: Optional[List[Dict[str, float]]],
        right_hand_landmarks: Optional[List[Dict[str, float]]],
        prev_spatial: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert runtime MediaPipe landmarks (8 upper body + 21 left hand + 21 right hand) into exact 300-D feature vector."""
        # 8 upper body landmarks (indices 11, 12, 13, 14, 15, 16, 23, 24)
        body_coords = np.zeros((8, 3), dtype=np.float32)
        if pose_landmarks:
            for i, p_idx in enumerate(self.config.upper_body_pose_indices):
                if p_idx < len(pose_landmarks):
                    pt = pose_landmarks[p_idx]
                    body_coords[i, 0] = pt.get("x", 0.0)
                    body_coords[i, 1] = pt.get("y", 0.0)
                    body_coords[i, 2] = pt.get("z", 0.0)

        # 21 Left hand landmarks
        lh_coords = np.zeros((21, 3), dtype=np.float32)
        if left_hand_landmarks:
            for i in range(min(21, len(left_hand_landmarks))):
                pt = left_hand_landmarks[i]
                lh_coords[i, 0] = pt.get("x", 0.0)
                lh_coords[i, 1] = pt.get("y", 0.0)
                lh_coords[i, 2] = pt.get("z", 0.0)

        # 21 Right hand landmarks
        rh_coords = np.zeros((21, 3), dtype=np.float32)
        if right_hand_landmarks:
            for i in range(min(21, len(right_hand_landmarks))):
                pt = right_hand_landmarks[i]
                rh_coords[i, 0] = pt.get("x", 0.0)
                rh_coords[i, 1] = pt.get("y", 0.0)
                rh_coords[i, 2] = pt.get("z", 0.0)

        all_pts = np.concatenate([body_coords, lh_coords, rh_coords], axis=0)  # [50, 3]

        # Shoulder normalization (index 0 is left shoulder, index 1 is right shoulder)
        l_sh = all_pts[0, :2]
        r_sh = all_pts[1, :2]
        sh_dist = np.linalg.norm(l_sh - r_sh)
        if sh_dist < 1e-4:
            sh_dist = 1.0
        torso_c = (l_sh + r_sh) / 2.0

        all_pts[:, :2] = (all_pts[:, :2] - torso_c) / sh_dist
        all_pts[:, 2] = (all_pts[:, 2] - all_pts[0:2, 2].mean()) / sh_dist
        spatial = all_pts.flatten()  # [150]

        if not self.config.include_motion_deltas:
            return spatial, spatial

        # Temporal delta
        if prev_spatial is not None:
            delta = spatial - prev_spatial
        else:
            delta = np.zeros_like(spatial)

        combined = np.concatenate([spatial, delta], axis=-1)  # [300]
        return combined, spatial
