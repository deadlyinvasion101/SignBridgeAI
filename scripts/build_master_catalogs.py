"""SignBridge AI — Build Master Catalogs for ISL-CSLTR and ISLVT.

1. ISL-CSLTR Master Catalog:
   - 101 gloss sentences
   - 687 MP4 videos mapped by sentence and signer
   - 19,899 frame images mapped by sentence and signer (1 to 7)
   - Reconciles 687 vs 700 sequence discrepancy

2. ISLVT Master Catalog:
   - 78 sentence targets (1 to 81, skipping 27, 42, 78)
   - 152 MOV videos mapped by sentence and view (frontal vs side)
   - English, Marathi, ISL gloss annotations
   - Pairs frontal and side views strictly together
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET
import pandas as pd

project_root = Path(__file__).resolve().parent.parent
meta_dir = project_root / 'datasets' / 'metadata'

# ==============================================================================
# 1. ISL-CSLTR Master Catalog
# ==============================================================================
print("--- Building ISL-CSLTR Master Catalog ---")
with open(meta_dir / 'isl_csltr' / 'archive_file_index_zip64.json', 'r', encoding='utf-8') as f:
    entries = json.load(f)

# Glosses
gloss_file = meta_dir / 'isl_csltr' / 'ISL Corpus sign glosses.csv'
csltr_glosses = {}
with open(gloss_file, 'r', encoding='utf-8', errors='ignore') as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        if len(row) >= 2 and row[0].strip():
            # normalize spacing
            raw_s = row[0].strip()
            norm_s = " ".join(raw_s.lower().split())
            csltr_glosses[norm_s] = {
                'raw_sentence': raw_s,
                'gloss': row[1].strip()
            }

# Group MP4s
csltr_mp4s = defaultdict(list)
for e in entries:
    fname = e['filename'].replace('\\', '/')
    if fname.lower().endswith('.mp4') and 'videos_sentence_level' in fname.lower():
        parts = fname.split('/')
        if len(parts) >= 4:
            s_folder = " ".join(parts[2].strip().lower().split())
            csltr_mp4s[s_folder].append({
                'filename': parts[3],
                'full_path': fname,
                'size': e['size'],
                'offset': e['offset'],
            })

# Group Frames by sentence and signer
csltr_frames = defaultdict(lambda: defaultdict(list))
for e in entries:
    fname = e['filename'].replace('\\', '/')
    if fname.lower().endswith('.jpg') and 'frames_sentence_level' in fname.lower():
        parts = fname.split('/')
        if len(parts) >= 5:
            s_folder = " ".join(parts[2].strip().lower().split())
            signer = parts[3].strip()
            csltr_frames[s_folder][signer].append(e)

# Reconcile sentences
csltr_catalog = []
all_sentences = sorted(list(set(list(csltr_glosses.keys()) + list(csltr_mp4s.keys()))))

for s in all_sentences:
    # Check folder name match
    g_info = csltr_glosses.get(s)
    if not g_info:
        # Check if collapsed without space (e.g. which collegeschool are you from)
        for g_k, g_v in csltr_glosses.items():
            if g_k.replace(" ", "") == s.replace(" ", ""):
                g_info = g_v
                break

    mp4_list = csltr_mp4s.get(s, [])
    if not mp4_list:
        for m_k, m_v in csltr_mp4s.items():
            if m_k.replace(" ", "") == s.replace(" ", ""):
                mp4_list = m_v
                break

    frames_dict = csltr_frames.get(s, {})
    if not frames_dict:
        for f_k, f_v in csltr_frames.items():
            if f_k.replace(" ", "") == s.replace(" ", ""):
                frames_dict = f_v
                break

    csltr_catalog.append({
        'sentence_norm': s,
        'english_sentence': g_info['raw_sentence'] if g_info else s,
        'isl_gloss': g_info['gloss'] if g_info else "",
        'video_count': len(mp4_list),
        'video_files': [m['filename'] for m in mp4_list],
        'signers_in_frames': sorted(list(frames_dict.keys()), key=lambda x: int(x) if x.isdigit() else 99),
        'total_frames': sum(len(flist) for flist in frames_dict.values()),
        'annotated': bool(g_info),
        'has_all_7_signers_frames': len(frames_dict) == 7,
        'has_native_deaf_signer1': '1' in frames_dict,
        'has_native_deaf_signer7': '7' in frames_dict,
    })

print(f"Total CSLTR catalog entries: {len(csltr_catalog)}")
csltr_df = pd.DataFrame(csltr_catalog)
csltr_df.to_csv(meta_dir / 'isl_csltr_master_catalog.csv', index=False)
with open(meta_dir / 'isl_csltr_master_catalog.json', 'w', encoding='utf-8') as f:
    json.dump(csltr_catalog, f, indent=2)

# ==============================================================================
# 2. ISLVT Master Catalog
# ==============================================================================
print("\n--- Building ISLVT Master Catalog ---")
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

islvt_rows = read_xlsx(meta_dir / 'marathi-English_ISLgloss1.xlsx')
with open(meta_dir / 'islvt_all_files.json', 'r', encoding='utf-8') as f:
    islvt_api_files = json.load(f)

# Group MOV files by sentence number
islvt_videos_by_num = defaultdict(dict)
for f in islvt_api_files:
    fname = f['filename'].strip()
    if not fname.lower().endswith('.mov'):
        continue
    m = re.match(r'^(\d+)\s*(.*)\.mov$', fname, re.IGNORECASE)
    if m:
        num = int(m.group(1))
        rest = m.group(2).strip().lower()
        if '(2)' in rest or 'side' in rest or 'copy' in rest or rest.endswith(' 2'):
            view = 'side'
        else:
            view = 'frontal'
        # If view already occupied, record as alternate/duplicate
        if view in islvt_videos_by_num[num]:
            view = f"{view}_dup"
        islvt_videos_by_num[num][view] = f

islvt_catalog = []
for r in islvt_rows[1:]:
    if len(r) >= 4 and r[0].strip() and r[1].strip():
        sr_no = int(r[0].strip())
        en = r[1].strip()
        mr = r[2].strip() if len(r) > 2 else ""
        gloss = r[3].strip()

        v_dict = islvt_videos_by_num.get(sr_no, {})
        front_v = v_dict.get('frontal')
        side_v = v_dict.get('side')

        islvt_catalog.append({
            'sentence_id': sr_no,
            'english_sentence': en,
            'marathi_sentence': mr,
            'isl_gloss': gloss,
            'signer_id': 'signer_prof_01',
            'has_frontal_view': bool(front_v),
            'has_side_view': bool(side_v),
            'has_both_views': bool(front_v and side_v),
            'frontal_filename': front_v['filename'] if front_v else None,
            'frontal_size_bytes': front_v['size'] if front_v else None,
            'frontal_sha256': front_v['content_details']['sha256_hash'] if front_v else None,
            'frontal_download_url': front_v['content_details']['download_url'] if front_v else None,
            'side_filename': side_v['filename'] if side_v else None,
            'side_size_bytes': side_v['size'] if side_v else None,
            'side_sha256': side_v['content_details']['sha256_hash'] if side_v else None,
            'side_download_url': side_v['content_details']['download_url'] if side_v else None,
        })

print(f"Total ISLVT catalog entries: {len(islvt_catalog)}")
islvt_df = pd.DataFrame(islvt_catalog)
islvt_df.to_csv(meta_dir / 'islvt_master_catalog.csv', index=False)
with open(meta_dir / 'islvt_master_catalog.json', 'w', encoding='utf-8') as f:
    json.dump(islvt_catalog, f, indent=2)

print("Master catalogs saved successfully!")
