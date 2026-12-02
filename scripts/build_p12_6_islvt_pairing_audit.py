"""SignBridge AI — Phase 12.6 Auditable ISLVT Sentence-to-View Pairing Mapping."""

import json
from pathlib import Path
import re
from collections import defaultdict
import pandas as pd

project_root = Path(__file__).resolve().parent.parent

def build_pairing_audit():
    # Load Mendeley catalog
    with open(project_root / 'datasets' / 'metadata' / 'islvt_all_files.json', 'r', encoding='utf-8') as f:
        all_files = json.load(f)

    islvt_cat = pd.read_csv(project_root / 'datasets' / 'metadata' / 'islvt_master_catalog.csv').set_index('sentence_id').to_dict('index')

    movs = [f['filename'] for f in all_files if f['filename'].lower().endswith('.mov')]

    # Group files by sentence_num and view
    by_sr = defaultdict(lambda: defaultdict(list))
    for m in movs:
        match = re.match(r'^(\d+)\s*(.*)\.mov$', m.strip(), re.IGNORECASE)
        if match:
            sr = int(match.group(1))
            rest = match.group(2).strip().lower()
            view = 'side' if ('(2)' in rest or 'side' in rest or 'copy' in rest or rest.endswith(' 2')) else 'frontal'
            by_sr[sr][view].append(m)

    val_srs = {31, 35, 53, 32, 33, 34, 36, 54, 55, 56}
    test_srs = {18, 21, 75, 76, 77, 79, 80, 81, 23, 24}

    records = []
    for sr in sorted(by_sr.keys()):
        meta = islvt_cat.get(sr, {})
        v_dict = by_sr[sr]
        f_list = v_dict.get('frontal', [])
        s_list = v_dict.get('side', [])

        has_f = len(f_list) > 0
        has_s = len(s_list) > 0

        if has_f and has_s:
            status = 'dual_view_pair'
        elif has_f and not has_s:
            status = 'frontal_only'
        else:
            status = 'side_only'

        if sr in test_srs:
            split = 'test'
        elif sr in val_srs:
            split = 'val'
        else:
            split = 'train'

        f_dup = f_list[1:] if len(f_list) > 1 else []
        s_dup = s_list[1:] if len(s_list) > 1 else []
        all_dup = f_dup + s_dup

        f_sample = f"islvt_s{sr:03d}_frontal" if has_f else ""
        s_sample = f"islvt_s{sr:03d}_side" if has_s else ""

        records.append({
            'sentence_num': sr,
            'sentence_id': f"islvt_s{sr:03d}",
            'english_sentence': meta.get('english_sentence', ''),
            'isl_gloss': meta.get('isl_gloss', ''),
            'pairing_status': status,
            'frontal_filename': f_list[0] if has_f else "",
            'frontal_sample_id': f_sample,
            'frontal_feature_exists': (project_root / 'datasets' / 'processed' / 'conversational' / f"{f_sample}.npy").exists() if has_f else False,
            'side_filename': s_list[0] if has_s else "",
            'side_sample_id': s_sample,
            'side_feature_exists': (project_root / 'datasets' / 'processed' / 'conversational' / f"{s_sample}.npy").exists() if has_s else False,
            'duplicate_files_count': len(all_dup),
            'duplicate_filenames': str(all_dup) if all_dup else "",
            'split': split,
        })

    df = pd.DataFrame(records)
    out_csv = project_root / 'logs' / 'p12_6_islvt_sentence_to_view_mapping.csv'
    df.to_csv(out_csv, index=False)

    out_json = project_root / 'logs' / 'p12_6_islvt_sentence_to_view_mapping.json'
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2)

    print(f"ISLVT Sentence-to-View Mapping saved to: {out_csv}")
    print(f"Summary:")
    print(df['pairing_status'].value_counts())
    print(f"Total duplicate files flagged: {df['duplicate_files_count'].sum()}")
    return df

if __name__ == '__main__':
    build_pairing_audit()
