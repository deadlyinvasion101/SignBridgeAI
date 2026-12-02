"""SignBridge AI — Extract 300-D Face-Free Features for Conversational Pilot (ISLVT & ISL-CSLTR).

Strictly enforces:
- 8 upper body pose landmarks (shoulders 11/12, elbows 13/14, wrists 15/16, hips 23/24).
- 21 left hand landmarks + 21 right hand landmarks.
- Total 50 landmarks x 3 spatial coordinates = 150 spatial dimensions.
- First order temporal velocity deltas = 150 velocity dimensions.
- Standardized 300-D representation (zero face mesh, zero nose, zero eye tracking).
- Torso center origin + shoulder-width scale normalization.
- Saves .npy arrays to datasets/processed/conversational/ and builds conversational manifest.
"""

import json
from pathlib import Path
import re
import sys
import time
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

import mediapipe as mp

models_dir = project_root / "models" / "mediapipe"
raw_islvt_dir = project_root / "datasets" / "raw" / "islvt"
raw_csltr_dir = project_root / "datasets" / "raw" / "isl_csltr" / "Frames_Sentence_Level"
processed_dir = project_root / "datasets" / "processed" / "conversational"
processed_dir.mkdir(parents=True, exist_ok=True)

POSE_INDICES = [11, 12, 13, 14, 15, 16, 23, 24] # 8 upper-body landmarks (Zero nose, zero face)
NUM_HAND_POINTS = 21

def assign_hands(hand_landmarks_list, handedness_list):
    left_hand = None
    right_hand = None
    for landmarks, handedness in zip(hand_landmarks_list, handedness_list):
        coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
        if coords.shape[0] != NUM_HAND_POINTS:
            continue
        label = handedness[0].category_name if handedness else "Right"
        if label == "Left":
            left_hand = coords
        else:
            right_hand = coords
    return left_hand, right_hand

class Video300DExtractor:
    def __init__(self):
        vision = mp.tasks.vision
        base_options = mp.tasks.BaseOptions
        running_mode = vision.RunningMode.VIDEO

        hand_opts = vision.HandLandmarkerOptions(
            base_options=base_options(model_asset_path=str(models_dir / "hand_landmarker.task")),
            running_mode=running_mode,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(hand_opts)

        pose_opts = vision.PoseLandmarkerOptions(
            base_options=base_options(model_asset_path=str(models_dir / "pose_landmarker_full.task")),
            running_mode=running_mode,
            min_pose_detection_confidence=0.5,
        )
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(pose_opts)
        self._last_ts = -1

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: int):
        self._last_ts = max(int(timestamp_ms), self._last_ts + 1)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        
        pose_res = self.pose_landmarker.detect_for_video(mp_image, self._last_ts)
        hand_res = self.hand_landmarker.detect_for_video(mp_image, self._last_ts)

        # 1. Pose 8 landmarks: [8, 3]
        if pose_res.pose_landmarks:
            raw_p = pose_res.pose_landmarks[0]
            pose_pts = np.array([[raw_p[idx].x, raw_p[idx].y, raw_p[idx].z] for idx in POSE_INDICES], dtype=np.float32)
        else:
            pose_pts = np.zeros((8, 3), dtype=np.float32)

        # 2. Hands 21 + 21: [42, 3]
        left_h, right_h = assign_hands(hand_res.hand_landmarks, hand_res.handedness)
        left_pts = left_h if left_h is not None else np.zeros((21, 3), dtype=np.float32)
        right_pts = right_h if right_h is not None else np.zeros((21, 3), dtype=np.float32)

        # Combine: 8 + 21 + 21 = 50 landmarks: [50, 3]
        pts_50 = np.concatenate([pose_pts, left_pts, right_pts], axis=0)

        # Normalization:
        # Shoulders are index 0 (left 11) and index 1 (right 12)
        l_sh = pose_pts[0, :2]
        r_sh = pose_pts[1, :2]
        sh_dist = np.linalg.norm(l_sh - r_sh)
        if sh_dist < 0.01:
            sh_dist = 1.0
        else:
            sh_dist = max(sh_dist, 0.05)
        
        torso_center = (l_sh + r_sh) / 2.0
        norm_pts = pts_50.copy()
        norm_pts[:, :2] = (norm_pts[:, :2] - torso_center) / sh_dist
        shoulder_depth = (pose_pts[0, 2] + pose_pts[1, 2]) / 2.0
        norm_pts[:, 2] = (norm_pts[:, 2] - shoulder_depth) / sh_dist

        spatial_150 = norm_pts.flatten() # [150]
        return spatial_150

    def process_video_frames(self, frames_list, fps=25.0):
        spatial_list = []
        for i, f in enumerate(frames_list):
            ts = int(i * (1000.0 / fps))
            s150 = self.process_frame(f, ts)
            spatial_list.append(s150)
        
        spatial_arr = np.array(spatial_list, dtype=np.float32) # [T, 150]
        T = len(spatial_arr)
        
        # Velocity deltas [T, 150]
        vel = np.zeros_like(spatial_arr)
        if T > 1:
            vel[1:] = spatial_arr[1:] - spatial_arr[:-1]
        
        # 300-D features: [T, 300]
        feats_300 = np.concatenate([spatial_arr, vel], axis=-1)
        feats_300 = np.nan_to_num(feats_300, nan=0.0, posinf=0.0, neginf=0.0)
        return feats_300

    def close(self):
        try:
            self.hand_landmarker.close()
            self.pose_landmarker.close()
        except:
            pass

def extract_all():
    extractor = Video300DExtractor()
    records = []

    # 1. Process ISLVT Videos
    print("\n--- 1. Processing ISLVT Videos ---")
    islvt_videos = list(raw_islvt_dir.glob("*.MOV"))
    print(f"Found {len(islvt_videos)} ISLVT video files in {raw_islvt_dir}")

    # Load master mapping
    import xml.etree.ElementTree as ET, zipfile
    with zipfile.ZipFile(project_root / 'datasets' / 'metadata' / 'marathi-English_ISLgloss1.xlsx') as z:
        tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
        strings = [elem.text for elem in tree.iter('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t') if elem.text]
        tree2 = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        islvt_rows = []
        for row in tree2.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row'):
            row_vals = []
            for c in row.findall('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c'):
                v = c.find('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v')
                val = strings[int(v.text)] if (v is not None and v.text is not None and c.get('t')=='s') else (v.text if v is not None and v.text is not None else '')
                row_vals.append(val)
            islvt_rows.append(row_vals)
    
    islvt_map = {}
    for r in islvt_rows[1:]:
        if len(r) >= 4 and r[0].isdigit():
            sr_no = int(r[0])
            islvt_map[sr_no] = {
                "english": r[1].strip(),
                "marathi": r[2].strip(),
                "gloss": r[3].strip().upper()
            }

    for vpath in islvt_videos:
        m = re.match(r"^(\d+)\s+", vpath.name)
        if not m:
            continue
        sr = int(m.group(1))
        meta = islvt_map.get(sr, {"english": vpath.stem, "marathi": "", "gloss": vpath.stem.upper()})
        
        is_side = ' (2)' in vpath.name or ' 2' in vpath.name
        cam_view = "side" if is_side else "frontal"
        clean_id = f"islvt_s{sr:03d}_{cam_view}"
        proc_out = processed_dir / f"{clean_id}.npy"

        # Read frames
        cap = cv2.VideoCapture(str(vpath))
        frames = []
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        if len(frames) == 0:
            continue

        feats_300 = extractor.process_video_frames(frames, fps=fps)
        np.save(proc_out, feats_300.astype(np.float32))
        print(f"Extracted {clean_id}: {feats_300.shape} -> {proc_out.name}")

        records.append({
            "sample_id": clean_id,
            "collection_type": "translation",
            "dataset_source": "islvt",
            "signer_id": "signer_prof_01",
            "video_ref": f"islvt_sentence_{sr:03d}",
            "camera_view": cam_view,
            "isl_gloss": meta["gloss"],
            "english_translation": meta["english"],
            "additional_language": meta["marathi"],
            "annotation_level": "sentence",
            "duration_sec": round(len(frames) / fps, 2),
            "frame_count": len(frames),
            "fps": fps,
            "has_300d_features": True,
            "feature_path": f"processed/conversational/{proc_out.name}",
            "split": "train" if sr <= 54 else ("dev" if sr <= 65 else "test"),
            "license": "CC BY 4.0",
        })

    # 2. Process ISL-CSLTR Extracted Frame Sequences
    print("\n--- 2. Processing ISL-CSLTR Extracted Frame Sequences ---")
    gloss_df = pd.read_csv(project_root / "datasets" / "metadata" / "isl_csltr" / "ISL Corpus sign glosses.csv")
    gloss_map = dict(zip(gloss_df["Sentence"].str.strip().str.lower(), gloss_df["SIGN GLOSSES"].str.strip().str.upper()))

    if raw_csltr_dir.exists():
        for sent_dir in raw_csltr_dir.iterdir():
            if not sent_dir.is_dir():
                continue
            sent_text = sent_dir.name.strip()
            gloss = gloss_map.get(sent_text.lower(), sent_text.upper())

            for signer_dir in sent_dir.iterdir():
                if not signer_dir.is_dir():
                    continue
                signer_no = signer_dir.name.strip()
                img_files = sorted(list(signer_dir.glob("*.jpg")))
                if len(img_files) < 3:
                    continue

                frames = [cv2.imread(str(img)) for img in img_files if cv2.imread(str(img)) is not None]
                if len(frames) == 0:
                    continue

                clean_id = f"csltr_{sent_text.replace(' ', '_')[:20]}_signer{signer_no}"
                proc_out = processed_dir / f"{clean_id}.npy"
                feats_300 = extractor.process_video_frames(frames, fps=25.0)
                np.save(proc_out, feats_300.astype(np.float32))
                print(f"Extracted {clean_id}: {feats_300.shape} -> {proc_out.name}")

                # Signer disjoint partition:
                # Signer 1 & 7 are Native Deaf Signers from Navajeevan School.
                # Signer 7 is reserved as unseen Native Deaf test signer.
                # Signer 6 is dev.
                # Signers 1, 2, 3, 4, 5 are train.
                if signer_no == "7":
                    split = "test"
                    signer_id = "signer_07_native_deaf"
                elif signer_no == "6":
                    split = "dev"
                    signer_id = "signer_06_volunteer"
                elif signer_no == "1":
                    split = "train"
                    signer_id = "signer_01_native_deaf"
                else:
                    split = "train"
                    signer_id = f"signer_{int(signer_no):02d}_volunteer"

                records.append({
                    "sample_id": clean_id,
                    "collection_type": "translation",
                    "dataset_source": "isl_csltr",
                    "signer_id": signer_id,
                    "video_ref": f"csltr_{sent_text.replace(' ', '_')[:20]}",
                    "camera_view": "frontal",
                    "isl_gloss": gloss,
                    "english_translation": sent_text,
                    "additional_language": None,
                    "annotation_level": "sentence",
                    "duration_sec": round(len(frames) / 25.0, 2),
                    "frame_count": len(frames),
                    "fps": 25.0,
                    "has_300d_features": True,
                    "feature_path": f"processed/conversational/{proc_out.name}",
                    "split": split,
                    "license": "CC BY 4.0",
                })

    extractor.close()
    
    # Save Conversational Pilot Manifest
    pilot_manifest_path = project_root / "datasets" / "metadata" / "conversational_pilot_manifest.csv"
    pilot_df = pd.DataFrame(records)
    pilot_df.to_csv(pilot_manifest_path, index=False)
    print(f"\nSaved conversational pilot manifest ({len(pilot_df)} samples) to: {pilot_manifest_path}")
    return pilot_df

if __name__ == "__main__":
    extract_all()
