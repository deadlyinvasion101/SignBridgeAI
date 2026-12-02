"""SignBridge AI — Phase 12.6 Normalization Investigation & Extreme Coordinate Analysis."""

import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent

def analyze_normalization():
    print("=======================================================")
    print("SignBridge AI — Phase 12.6 Normalization & Extreme Value Audit")
    print("=======================================================")

    manifest_p = project_root / 'datasets' / 'metadata' / 'conversational_manifest.csv'
    df = pd.read_csv(manifest_p)
    proc_dir = project_root / 'datasets' / 'processed' / 'conversational'

    # 1. Identify and inspect arrays with extreme coordinates (> 10.0)
    extreme_records = []
    all_max_coords = []
    all_stds_by_view = {'frontal': [], 'side': []}
    all_stds_by_source = {'isl_csltr': [], 'islvt': []}

    for idx, r in df.iterrows():
        fpath = proc_dir / f"{r['sample_id']}.npy"
        if not fpath.exists():
            continue
        arr = np.load(fpath)
        spatial = arr[:, :150]
        max_val = float(np.abs(spatial).max())
        std_val = float(spatial.std())
        all_max_coords.append(max_val)

        view = r['camera_view']
        source = r['dataset_source']
        if view in all_stds_by_view:
            all_stds_by_view[view].append(std_val)
        if source in all_stds_by_source:
            all_stds_by_source[source].append(std_val)

        if max_val > 10.0:
            # Find which landmark index had the max value
            # 0..23 = 8 pose landmarks (x,y,z each)
            # 24..86 = 21 left hand landmarks
            # 87..149 = 21 right hand landmarks
            frame_idx, feat_idx = np.unravel_index(np.argmax(np.abs(spatial)), spatial.shape)
            lm_idx = feat_idx // 3
            coord_type = ['x', 'y', 'z'][feat_idx % 3]

            if lm_idx < 8:
                lm_group = "upper_body_pose"
            elif lm_idx < 29:
                lm_group = f"left_hand_pt_{lm_idx-8}"
            else:
                lm_group = f"right_hand_pt_{lm_idx-29}"

            extreme_records.append({
                'sample_id': r['sample_id'],
                'dataset_source': r['dataset_source'],
                'signer_id': r['signer_id'],
                'camera_view': r['camera_view'],
                'max_coordinate': round(max_val, 2),
                'frame_index': int(frame_idx),
                'landmark_group': lm_group,
                'coordinate_axis': coord_type,
                'total_frames': arr.shape[0],
            })

    df_extreme = pd.DataFrame(extreme_records)
    out_csv = project_root / 'logs' / 'p12_6_extreme_coordinates_audit.csv'
    df_extreme.to_csv(out_csv, index=False)

    print(f"Total samples with max coord > 10.0: {len(df_extreme)} / {len(df)}")
    print("\nExtreme coordinate breakdown by dataset source and camera view:")
    if len(df_extreme) > 0:
        print(pd.crosstab(df_extreme['dataset_source'], df_extreme['camera_view']))
        print("\nExtreme coordinate breakdown by landmark group:")
        print(df_extreme['landmark_group'].value_counts())
        print("\nSample extreme entries:")
        for _, row in df_extreme.head(5).iterrows():
            print(f"  {row['sample_id']} ({row['camera_view']}): max={row['max_coordinate']} in {row['landmark_group']} (axis {row['coordinate_axis']})")

    # 2. Controlled Experiment: Shoulder-Width vs. Torso-Length Normalization
    print("\n--- 2. Controlled Normalization Comparison Experiment ---")
    # Test on a representative subset of 20 samples (10 frontal, 10 side from ISLVT)
    islvt_frontal = df[(df['dataset_source'] == 'islvt') & (df['camera_view'] == 'frontal')].head(10)
    islvt_side = df[(df['dataset_source'] == 'islvt') & (df['camera_view'] == 'side')].head(10)
    test_samples = pd.concat([islvt_frontal, islvt_side])

    from extract_conversational_features import Video300DExtractor
    extractor = Video300DExtractor()

    comp_results = []
    for _, r in test_samples.iterrows():
        mov_path = project_root / r['original_video_path']
        if not mov_path.exists():
            continue

        cap = cv2.VideoCapture(str(mov_path))
        shoulder_stds = []
        torso_stds = []
        shoulder_scales = []
        torso_scales = []

        ts_ms = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            import mediapipe as mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            pose_res = extractor.pose_landmarker.detect_for_video(mp_image, max(int(ts_ms), extractor._last_ts + 1))
            extractor._last_ts = max(int(ts_ms), extractor._last_ts + 1)
            ts_ms += 40

            if pose_res.pose_landmarks:
                raw_p = pose_res.pose_landmarks[0]
                pts = np.array([[raw_p[idx].x, raw_p[idx].y, raw_p[idx].z] for idx in [11, 12, 13, 14, 15, 16, 23, 24]], dtype=np.float32)

                # Shoulders (11=0, 12=1), Hips (23=6, 24=7)
                l_sh = pts[0, :2]
                r_sh = pts[1, :2]
                l_hip = pts[6, :2]
                r_hip = pts[7, :2]

                # Center
                center = 0.5 * (l_sh + r_sh)

                # Method A: Shoulder scale
                sh_scale = max(float(np.linalg.norm(l_sh - r_sh)), 0.1)
                shoulder_scales.append(sh_scale)

                # Method B: Torso scale (mid-shoulder to mid-hip vertical length)
                mid_hip = 0.5 * (l_hip + r_hip)
                torso_scale = max(float(np.linalg.norm(center - mid_hip)), 0.1)
                torso_scales.append(torso_scale)

        cap.release()

        if shoulder_scales and torso_scales:
            comp_results.append({
                'sample_id': r['sample_id'],
                'camera_view': r['camera_view'],
                'mean_shoulder_scale': round(float(np.mean(shoulder_scales)), 4),
                'mean_torso_scale': round(float(np.mean(torso_scales)), 4),
                'scale_ratio_torso_over_shoulder': round(float(np.mean(torso_scales) / np.mean(shoulder_scales)), 2),
            })

    df_comp = pd.DataFrame(comp_results)
    out_comp_csv = project_root / 'logs' / 'p12_6_normalization_comparison_results.csv'
    df_comp.to_csv(out_comp_csv, index=False)

    print(f"\nNormalization Comparison Summary across Camera Views:")
    view_summary = df_comp.groupby('camera_view')[['mean_shoulder_scale', 'mean_torso_scale', 'scale_ratio_torso_over_shoulder']].mean()
    print(view_summary.to_string())

    report = {
        'total_samples_audited': len(df),
        'extreme_coordinate_samples_count': len(df_extreme),
        'extreme_coordinate_samples': extreme_records,
        'frontal_spatial_std_mean': round(float(np.mean(all_stds_by_view['frontal'])), 4),
        'side_spatial_std_mean': round(float(np.mean(all_stds_by_view['side'])), 4),
        'isl_csltr_spatial_std_mean': round(float(np.mean(all_stds_by_source['isl_csltr'])), 4),
        'islvt_spatial_std_mean': round(float(np.mean(all_stds_by_source['islvt'])), 4),
        'view_summary': view_summary.to_dict(),
    }

    with open(project_root / 'logs' / 'p12_6_normalization_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    return report

if __name__ == '__main__':
    analyze_normalization()
