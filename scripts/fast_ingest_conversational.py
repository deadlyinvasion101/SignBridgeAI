"""SignBridge AI — High-Speed Chunked Ingestion for Conversational ISL (ISL-CSLTR & ISLVT).

Uses contiguous byte-range block requests for sub-second ISL-CSLTR frame extraction
and multithreaded downloads for ISLVT multi-view videos.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import struct
import sys
import zlib
import cv2
import numpy as np
import pandas as pd
import requests

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))
sys.path.insert(0, str(project_root / "scripts"))

from extract_conversational_features import Video300DExtractor

csltr_archive_url = 'https://data.mendeley.com/public-files/datasets/kcmpdxky7p/files/c14c8953-be53-4c7a-85d5-5bcd7e79d86e/file_downloaded'

def extract_csltr_contiguous_block(f_entries, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    f_entries = sorted(f_entries, key=lambda x: x['offset'])
    start_offset = f_entries[0]['offset']
    last_entry = f_entries[-1]
    span = (last_entry['offset'] - start_offset) + last_entry['size'] + 10000

    print(f"Fetching chunk from {start_offset} ({span / (1024*1024):.2f} MB) for {len(f_entries)} frames...")
    headers = {'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={start_offset}-{start_offset + span - 1}'}
    r = requests.get(csltr_archive_url, headers=headers, timeout=40)
    data = r.content

    extracted = 0
    for e in f_entries:
        rel_offset = e['offset'] - start_offset
        if rel_offset < 0 or rel_offset + 30 > len(data):
            continue
        if data[rel_offset:rel_offset+4] != b'PK\x03\x04':
            continue

        comp_method = struct.unpack('<H', data[rel_offset+8:rel_offset+10])[0]
        comp_size = struct.unpack('<I', data[rel_offset+18:rel_offset+22])[0]
        fname_len = struct.unpack('<H', data[rel_offset+26:rel_offset+28])[0]
        extra_len = struct.unpack('<H', data[rel_offset+28:rel_offset+30])[0]

        h_size = 30 + fname_len + extra_len
        payload = data[rel_offset + h_size : rel_offset + h_size + comp_size]

        fname = Path(e['filename']).name
        dest = out_dir / fname

        if comp_method == 0:
            payload_data = payload
        elif comp_method == 8:
            try:
                payload_data = zlib.decompressobj(-15).decompress(payload)
            except Exception:
                continue
        else:
            continue

        dest.write_bytes(payload_data)
        extracted += 1

    print(f"Extracted {extracted} / {len(f_entries)} frames to {out_dir}")
    return extracted

def fast_ingest_isl_csltr():
    print("\n--- 1. Ingesting ISL-CSLTR Frames (Signers 6 & 7) ---")
    index_path = project_root / 'datasets' / 'metadata' / 'isl_csltr' / 'archive_file_index.json'
    with open(index_path, 'r', encoding='utf-8') as f:
        entries = json.load(f)

    # Signer 6 (Val)
    s6_entries = [e for e in entries if 'are you free today/6/' in e['filename'].replace('\\', '/') and e['filename'].endswith('.jpg')]
    s6_dir = project_root / 'datasets' / 'raw' / 'isl_csltr' / 'Frames_Sentence_Level' / 'are you free today' / '6'
    extract_csltr_contiguous_block(s6_entries, s6_dir)

    # Signer 7 (Native Deaf Test)
    s7_entries = [e for e in entries if 'are you free today/7/' in e['filename'].replace('\\', '/') and e['filename'].endswith('.jpg')]
    s7_dir = project_root / 'datasets' / 'raw' / 'isl_csltr' / 'Frames_Sentence_Level' / 'are you free today' / '7'
    extract_csltr_contiguous_block(s7_entries, s7_dir)

def fast_download_islvt():
    print("\n--- 2. Ingesting ISLVT Multi-View Video Pairs ---")
    with open(project_root / 'datasets' / 'metadata' / 'islvt_all_files.json', 'r', encoding='utf-8') as f:
        files = json.load(f)

    # Target key sentences
    target_sr_nos = [1, 2, 6, 8, 10, 14, 53, 75, 76]
    out_dir = project_root / 'datasets' / 'raw' / 'islvt'
    out_dir.mkdir(parents=True, exist_ok=True)

    to_download = []
    for f in files:
        if not f['filename'].lower().endswith('.mov'):
            continue
        m = re.match(r'^(\d+)\s*(.*)\.mov$', f['filename'].strip(), re.IGNORECASE)
        if m and int(m.group(1)) in target_sr_nos:
            dest = out_dir / f['filename']
            if not (dest.exists() and dest.stat().st_size > 100000):
                to_download.append(f)

    print(f"Need to download {len(to_download)} ISLVT videos...")

    def download_one(f):
        dest = out_dir / f['filename']
        url = f['content_details']['download_url']
        headers = {'User-Agent': 'Mozilla/5.0'}
        try:
            r = requests.get(url, headers=headers, timeout=60)
            if r.status_code == 200:
                dest.write_bytes(r.content)
                print(f"  Downloaded: {dest.name} ({len(r.content) / (1024*1024):.2f} MB)")
                return True
        except Exception as e:
            print(f"  Error on {f['filename']}: {e}")
        return False

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(download_one, to_download))
    print(f"Downloaded {sum(results)} new videos.")

def extract_features_and_build_manifest():
    print("\n--- 3. Extracting 300-D Face-Free Features and Building Manifest ---")
    extractor = Video300DExtractor()
    proc_dir = project_root / 'datasets' / 'processed' / 'conversational'
    proc_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    # 3.1 ISLVT
    islvt_raw_dir = project_root / 'datasets' / 'raw' / 'islvt'
    islvt_meta_file = project_root / 'datasets' / 'metadata' / 'marathi-English_ISLgloss1.xlsx'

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

        # Split: sentence-disjoint (both views of same sentence stay in same split!)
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

    # 3.2 ISL-CSLTR
    csltr_meta_file = project_root / 'datasets' / 'metadata' / 'isl_csltr' / 'ISL Corpus sign glosses.csv'
    csltr_gloss_dict = {}
    if csltr_meta_file.exists():
        reader = pd.read_csv(csltr_meta_file)
        for _, r in reader.iterrows():
            csltr_gloss_dict[str(r.iloc[0]).strip().lower()] = str(r.iloc[1]).strip()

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
                        ts_ms += 40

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
    # Also overwrite conversational_pilot_manifest.csv so existing datasets read from the complete manifest
    df_manifest.to_csv(project_root / 'datasets' / 'metadata' / 'conversational_pilot_manifest.csv', index=False)

    print(f"\nSaved updated manifest: {len(df_manifest)} samples to {manifest_out}")
    print(f"Split breakdown:\n{df_manifest['split'].value_counts().to_string()}")
    print(f"Source breakdown:\n{df_manifest['dataset_source'].value_counts().to_string()}")
    print(f"Signers in manifest:\n{df_manifest['signer_id'].value_counts().to_string()}")

if __name__ == "__main__":
    extract_features_and_build_manifest()
