"""SignBridge AI — Phase 12.6 Stage B Text Evaluation Split Preparation.

Prepares a separate, strictly sentence-disjoint text evaluation split for future Stage B Seq2Seq experiments:
- Groups identical or equivalent English sentence targets across ISL-CSLTR and ISLVT.
- Guarantees zero text overlap between train, val, and test.
- Keeps Stage B offline from live UI.
"""

import json
from pathlib import Path
import re
import pandas as pd

project_root = Path(__file__).resolve().parent.parent

def prepare_stage_b_splits():
    manifest_p = project_root / 'datasets' / 'metadata' / 'conversational_manifest.csv'
    df = pd.read_csv(manifest_p)

    # Group by normalized English translation
    unique_sentences = {}
    for _, r in df.iterrows():
        eng_raw = str(r['english_translation']) if pd.notna(r['english_translation']) else ""
        eng_norm = " ".join(re.sub(r'[^a-zA-Z0-9\s]', ' ', eng_raw.lower()).split())
        if not eng_norm:
            continue

        sid = r['sentence_id']
        gloss = str(r['isl_gloss']) if pd.notna(r['isl_gloss']) else ""
        source = r['dataset_source']

        if eng_norm not in unique_sentences:
            unique_sentences[eng_norm] = {
                'normalized_english': eng_norm,
                'canonical_sentence_id': sid,
                'canonical_gloss': gloss,
                'sources': set([source]),
                'sample_count': 1,
            }
        else:
            unique_sentences[eng_norm]['sources'].add(source)
            unique_sentences[eng_norm]['sample_count'] += 1

    records = []
    for k, v in unique_sentences.items():
        records.append({
            'normalized_english': v['normalized_english'],
            'canonical_sentence_id': v['canonical_sentence_id'],
            'canonical_gloss': v['canonical_gloss'],
            'sources': ",".join(sorted(list(v['sources']))),
            'sample_count': v['sample_count'],
        })

    df_text = pd.DataFrame(records).sort_values('normalized_english').reset_index(drop=True)
    print(f"Total unique sentence targets across all sources: {len(df_text)}")

    # Deterministic partition with seed=42
    import random
    random.seed(42)
    indices = list(range(len(df_text)))
    random.shuffle(indices)

    # 135 train, 20 val, 20 test
    val_indices = set(indices[:20])
    test_indices = set(indices[20:40])
    train_indices = set(indices[40:])

    splits = []
    for i in range(len(df_text)):
        if i in val_indices:
            splits.append('val')
        elif i in test_indices:
            splits.append('test')
        else:
            splits.append('train')

    df_text['stage_b_split'] = splits

    out_csv = project_root / 'datasets' / 'metadata' / 'stage_b_text_evaluation_split.csv'
    df_text.to_csv(out_csv, index=False)

    out_json = project_root / 'datasets' / 'metadata' / 'stage_b_text_evaluation_split.json'
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(df_text.to_dict('records'), f, indent=2)

    print(f"Stage B text splits saved to {out_csv}")
    print("Split distribution:")
    print(df_text['stage_b_split'].value_counts())
    return df_text

if __name__ == '__main__':
    prepare_stage_b_splits()
