"""SignBridge AI — Complete Conversational Dataset Ingestion and Feature Extraction.

Ingests and processes:
1. ISL-CSLTR frame sequences across all 7 signers (native deaf signers 1 & 7, volunteer signers 2-6)
   for multiple conversational sentences:
   - 'are you free today' (signers 1-7)
   - 'can i help you' (signers 1-7)
   - 'thank you so much' (signers 1-7)
   - 'i am hungry' (signers 1-7)

2. ISLVT video pairs (frontal and side views) for diverse conversational sentences:
   - s001 ('hello how are you')
   - s002 ('welcome home')
   - s004 ('mother cooks food')
   - s006 ('girl is hungry')
   - s008 ('aunty is watring plants')
   - s010 ('grandfather is sick')
   - s014 ('baby is cute')
   - s053 ('water is cold')
   - s075 ('sleep well')
   - s076 ('he will comb his hair')

3. Extracts standardized 300-D face-free features (50 landmarks x 3 spatial + 150 velocities).
4. Generates comprehensive conversational manifest with train, validation, and test splits.
"""

from collections import defaultdict
import json
from pathlib import Path
import re
import struct
import sys
import time
import zipfile
import zlib
import cv2
import numpy as np
import pandas as pd
import requests

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

# Import feature extractor from existing script
from extract_conversational_features import Video300DExtractor

csltr_archive_url = 'https://data.mendeley.com/public-files/datasets/kcmpdxky7p/files/c14c8953-be53-4c7a-85d5-5bcd7e79d86e/file_downloaded'

def step1_extract_csltr_frames():
    print("\n--- 1. Ingesting ISL-CSLTR Frame Sequences across Signers 1-7 ---")
    index_path = project_root / 'datasets' / 'metadata' / 'isl_csltr' / 'archive_file_index.json'
    with open(index_path, 'r', encoding='utf-8') as f:
        entries = json.load(f)

    target_sentences = [
        "are you free today",
        "can i help you",
        "thank you so much",
        "i am hungry",
    ]

    # Map target frame files
    target_entries = []
    for e in entries:
        fname = e['filename'].replace('\\', '/')
        if fname.endswith('.jpg') and 'Frames_Sentence_Level' in fname:
            for s in target_sentences:
                if f"/{s}/" in fname:
                    target_entries.append((s, e))
                    break

    print(f"Total matching frame entries to process: {len(target_entries)}")
    out_base = project_root / "datasets" / "raw" / "isl_csltr"
    out_base.mkdir(parents=True, exist_ok=True)

    success = 0
    headers = {'User-Agent': 'Mozilla/5.0'}

    for sentence, entry in target_entries:
        fname = entry['filename']
        offset = entry['offset']
        rel_path = Path(fname.replace("ISL_CSLRT_Corpus/", ""))
        dest_path = out_base / rel_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        if dest_path.exists() and dest_path.stat().st_size > 0:
            success += 1
            continue

        fetch_len = min(2 * 1024 * 1024, entry['size'] + 5000)
        try:
            r = requests.get(
                csltr_archive_url,
                headers={'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={offset}-{offset + fetch_len - 1}'},
                timeout=15,
            )
            raw = r.content
            if raw[:4] != b'PK\x03\x04':
                continue
            compression_method = struct.unpack('<H', raw[8:10])[0]
            comp_size = struct.unpack('<I', raw[18:22])[0]
            fname_len = struct.unpack('<H', raw[26:28])[0]
            extra_len = struct.unpack('<H', raw[28:30])[0]
            header_size = 30 + fname_len + extra_len
            payload = raw[header_size:header_size + comp_size]

            if compression_method == 0:
                data = payload
            elif compression_method == 8:
                data = zlib.decompressobj(-15).decompress(payload)
            else:
                continue

            dest_path.write_bytes(data)
            success += 1
        except Exception as err:
            pass

    print(f"ISL-CSLTR extraction complete: {success} frames present in {out_base}")


def step2_download_islvt_videos():
    print("\n--- 2. Ingesting ISLVT Video Pairs ---")
    with open(project_root / 'datasets' / 'metadata' / 'islvt_all_files.json', 'r', encoding='utf-8') as f:
        files = json.load(f)

    target_sr_nos = [1, 2, 4, 6, 8, 10, 14, 53, 75, 76]
    out_dir = project_root / 'datasets' / 'raw' / 'islvt'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Filter MOV files matching target sr_nos
    to_download = []
    for f in files:
        if not f['filename'].lower().endswith('.mov'):
            continue
        m = re.match(r'^(\d+)\s*(.*)\.mov$', f['filename'].strip(), re.IGNORECASE)
        if m and int(m.group(1)) in target_sr_nos:
            to_download.append(f)

    print(f"Found {len(to_download)} videos matching target sentences {target_sr_nos}")

    headers = {'User-Agent': 'Mozilla/5.0'}
    for f in to_download:
        dest = out_dir / f['filename']
        if dest.exists() and dest.stat().st_size > 100000:
            continue
        url = f['content_details']['download_url']
        try:
            print(f"Downloading {f['filename']} ({f['size'] / (1024*1024):.2f} MB)...")
            r = requests.get(url, headers=headers, timeout=60)
            if r.status_code == 200:
                dest.write_bytes(r.content)
                print(f"  Saved {dest.name}")
            else:
                print(f"  Failed: HTTP {r.status_code}")
        except Exception as e:
            print(f"  Error downloading {f['filename']}: {e}")

    # Validate with OpenCV
    print("Validating downloaded ISLVT videos...")
    valid_count = 0
    for mov_path in out_dir.glob("*.MOV"):
        cap = cv2.VideoCapture(str(mov_path))
        if cap.isOpened():
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if frames > 10:
                valid_count += 1
                # print(f"  {mov_path.name}: {w}x{h} @ {fps:.1f} fps, {frames} frames")
    print(f"Valid ISLVT videos: {valid_count}")


def step3_extract_all_features():
    print("\n--- 3. Extracting 300-D Face-Free Features for All Samples ---")
    extractor = Video300DExtractor()
    proc_dir = project_root / 'datasets' / 'processed' / 'conversational'
    proc_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    # 3.1 Process ISLVT Videos
    islvt_raw_dir = project_root / 'datasets' / 'raw' / 'islvt'
    islvt_meta_file = project_root / 'datasets' / 'metadata' / 'marathi-English_ISLgloss1.xlsx'

    # Load sentence mappings
    import zipfile, xml.etree.ElementTree as ET
    def read_xlsx(path):
        with zipfile.ZipFile(path, 'r') as z:
            strings = []
            if 'xl/sharedStrings.xml' in z.namelist():
                tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
                for si in tree.findall('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si'):
                    t = ''.join([node.text or '' for node in si.iter() if node.text])
                    strings.append(t)
            sheet_tree = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
            rows = []
            for r in sheet_tree.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row'):
                row_vals = []
                for c in r.findall('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c'):
                    v = c.find('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v')
                    val = v.text if v is not None else ''
                    if c.get('t') == 's' and val.isdigit():
                        val = strings[int(val)]
                    row_vals.append(val)
                rows.append(row_vals)
        return rows

    islvt_meta_rows = read_xlsx(islvt_meta_file)
    islvt_dict = {}
    for r in islvt_meta_rows[1:]:
        if len(r) >= 4 and r[0].strip() and r[1].strip():
            sr = int(r[0].strip())
            islvt_dict[sr] = {
                'english': r[1].strip(),
                'marathi': r[2].strip() if len(r) > 2 else '',
                'gloss': r[3].strip(),
            }

    # Held out sentence for test: 75 ('sleep well') and 76 ('he will comb his hair')
    # Validation sentence: 53 ('water is cold')
    # Train sentences: 1, 2, 4, 6, 8, 10, 14
    for mov_path in sorted(islvt_raw_dir.glob("*.MOV")):
        m = re.match(r'^(\d+)\s*(.*)\.mov$', mov_path.name.strip(), re.IGNORECASE)
        if not m:
            continue
        sr = int(m.group(1))
        if sr not in islvt_dict:
            continue

        rest = m.group(2).strip().lower()
        if '(2)' in rest or 'side' in rest or 'copy' in rest or rest.endswith(' 2'):
            view = 'side'
        else:
            view = 'frontal'

        sample_id = f"islvt_s{sr:03d}_{view}"
        out_npy = proc_dir / f"{sample_id}.npy"

        # Determine split strictly by sentence
        if sr in [75, 76]:
            split = 'test'
        elif sr in [53]:
            split = 'val'
        else:
            split = 'train'

        meta = islvt_dict[sr]

        if not out_npy.exists():
            cap = cv2.VideoCapture(str(mov_path))
            frames_feats = []
            ts_ms = 0
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frame_dur_ms = int(1000.0 / fps)

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                feat_150 = extractor.process_frame(frame, ts_ms)
                frames_feats.append(feat_150)
                ts_ms += frame_dur_ms
            cap.release()

            if len(frames_feats) == 0:
                continue

            spatial_arr = np.array(frames_feats, dtype=np.float32)
            vel_arr = np.zeros_like(spatial_arr)
            vel_arr[1:] = spatial_arr[1:] - spatial_arr[:-1]
            feat_300 = np.concatenate([spatial_arr, vel_arr], axis=-1)
            np.save(out_npy, feat_300)
            print(f"Extracted {sample_id}: {feat_300.shape}")
        else:
            feat_300 = np.load(out_npy)

        manifest_rows.append({
            "sample_id": sample_id,
            "collection_type": "translation",
            "dataset_source": "islvt",
            "signer_id": "signer_prof_01",
            "video_ref": f"islvt_sentence_{sr:03d}",
            "camera_view": view,
            "isl_gloss": meta['gloss'],
            "english_translation": meta['english'],
            "additional_language": meta['marathi'],
            "annotation_level": "sentence",
            "duration_sec": round(feat_300.shape[0] / 25.0, 2),
            "frame_count": feat_300.shape[0],
            "fps": 25.0,
            "has_300d_features": True,
            "feature_path": f"processed/conversational/{sample_id}.npy",
            "split": split,
            "license": "CC BY 4.0",
        })

    # 3.2 Process ISL-CSLTR Sentences
    csltr_meta_file = project_root / 'datasets' / 'metadata' / 'isl_csltr' / 'ISL Corpus sign glosses.csv'
    csltr_gloss_dict = {}
    with open(csltr_meta_file, 'r', encoding='utf-8', errors='ignore') as f:
        reader = pd.read_csv(csltr_meta_file)
        for _, r in reader.iterrows():
            csltr_gloss_dict[str(r[0]).strip().lower()] = str(r[1]).strip()

    csltr_base = project_root / 'datasets' / 'raw' / 'isl_csltr' / 'Frames_Sentence_Level'
    if csltr_base.exists():
        for sent_dir in sorted(csltr_base.iterdir()):
            if not sent_dir.is_dir():
                continue
            sent_name = sent_dir.name.strip().lower()
            isl_gloss = csltr_gloss_dict.get(sent_name, sent_name.upper())

            for signer_dir in sorted(sent_dir.iterdir()):
                if not signer_dir.is_dir():
                    continue
                signer_num = signer_dir.name.strip()
                try:
                    s_id_int = int(signer_num)
                except ValueError:
                    continue

                if s_id_int == 1:
                    signer_id = "signer_01_native_deaf"
                    split = "train"
                elif s_id_int == 6:
                    signer_id = "signer_06_volunteer"
                    split = "val"
                elif s_id_int == 7:
                    signer_id = "signer_07_native_deaf"
                    split = "test"
                else:
                    signer_id = f"signer_{s_id_int:02d}_volunteer"
                    split = "train"

                clean_name = re.sub(r'[^a-z0-9]+', '_', sent_name).strip('_')
                sample_id = f"csltr_{clean_name}_signer{s_id_int}"
                out_npy = proc_dir / f"{sample_id}.npy"

                frame_files = sorted(list(signer_dir.glob("*.jpg")), key=lambda p: p.name)
                if len(frame_files) == 0:
                    continue

                if not out_npy.exists():
                    frames_feats = []
                    ts_ms = 0
                    for img_p in frame_files:
                        img = cv2.imread(str(img_p))
                        if img is None:
                            continue
                        f_150 = extractor.process_frame(img, ts_ms)
                        frames_feats.append(f_150)
                        ts_ms += 40  # 25 fps

                    if len(frames_feats) == 0:
                        continue

                    spatial_arr = np.array(frames_feats, dtype=np.float32)
                    vel_arr = np.zeros_like(spatial_arr)
                    vel_arr[1:] = spatial_arr[1:] - spatial_arr[:-1]
                    feat_300 = np.concatenate([spatial_arr, vel_arr], axis=-1)
                    np.save(out_npy, feat_300)
                    print(f"Extracted {sample_id}: {feat_300.shape}")
                else:
                    feat_300 = np.load(out_npy)

                manifest_rows.append({
                    "sample_id": sample_id,
                    "collection_type": "translation",
                    "dataset_source": "isl_csltr",
                    "signer_id": signer_id,
                    "video_ref": f"csltr_{clean_name}",
                    "camera_view": "frontal",
                    "isl_gloss": isl_gloss,
                    "english_translation": sent_name,
                    "additional_language": "",
                    "annotation_level": "sentence",
                    "duration_sec": round(feat_300.shape[0] / 25.0, 2),
                    "frame_count": feat_300.shape[0],
                    "fps": 25.0,
                    "has_300d_features": True,
                    "feature_path": f"processed/conversational/{sample_id}.npy",
                    "split": split,
                    "license": "CC BY 4.0",
                })

    df_manifest = pd.DataFrame(manifest_rows)
    manifest_out = project_root / 'datasets' / 'metadata' / 'conversational_manifest.csv'
    df_manifest.to_csv(manifest_out, index=False)
    # Also update pilot manifest pointer
    df_manifest.to_csv(project_root / 'datasets' / 'metadata' / 'conversational_pilot_manifest.csv', index=False)
    print(f"\nSaved updated manifest ({len(df_manifest)} samples) to: {manifest_out}")
    print(f"Split distribution:\n{df_manifest['split'].value_counts().to_string()}")
    print(f"Source distribution:\n{df_manifest['dataset_source'].value_counts().to_string()}")

if __name__ == "__main__":
    step1_extract_csltr_frames()
    step2_download_islvt_videos()
    step3_extract_all_features()
