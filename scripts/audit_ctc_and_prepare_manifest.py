"""SignBridge AI — Phase 12.6 Re-Audit CTC Feasibility and Update Manifest with Exclusions."""

import numpy as np
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
manifest_p = project_root / 'datasets' / 'metadata' / 'conversational_manifest.csv'

def audit_ctc():
    df = pd.read_csv(manifest_p)
    print(f"Total rows in manifest: {len(df)}")

    ctc_valid = []
    ctc_reasons = []

    for idx, r in df.iterrows():
        T = r['frame_count']
        raw_gloss = str(r['isl_gloss']) if pd.notna(r['isl_gloss']) else ""
        # Clean tokens: remove punctuation
        tokens = [t.strip('.,?!:;\"\'').upper() for t in raw_gloss.split() if t.strip('.,?!:;\"\'')]
        L = len(tokens)

        repeats = 0
        for i in range(len(tokens) - 1):
            if tokens[i] == tokens[i+1]:
                repeats += 1

        min_required = L + repeats
        # Conv1D subsampling with k=5, s=2, p=2:
        T_out = int(np.floor((T + 4 - 4 - 1) / 2)) + 1

        if T_out >= min_required:
            ctc_valid.append(True)
            ctc_reasons.append("valid")
        else:
            ctc_valid.append(False)
            ctc_reasons.append(f"T_stride2 ({T_out}) < min_required ({min_required} = {L} tokens + {repeats} repeats)")

    df['is_ctc_valid'] = ctc_valid
    df['ctc_exclusion_reason'] = ctc_reasons

    failures = df[~df['is_ctc_valid']]
    print(f"Total CTC stride-2 failures: {len(failures)}")
    for _, f in failures.iterrows():
        print(f"  EXCLUDE: {f['sample_id']} ({f['signer_id']}): {f['ctc_exclusion_reason']}")

    # Save updated manifest
    df.to_csv(manifest_p, index=False)
    # Also update pilot pointer for backward compatibility
    df.to_csv(project_root / 'datasets' / 'metadata' / 'conversational_pilot_manifest.csv', index=False)
    print("Updated conversational_manifest.csv with is_ctc_valid and ctc_exclusion_reason.")

    valid_df = df[df['is_ctc_valid']]
    print("\n=== Stage A Eligible Samples (CTC Valid) ===")
    print(f"Total valid samples: {len(valid_df)} / {len(df)}")
    print(f"Split breakdown:\n{valid_df['split'].value_counts().to_string()}")
    print("\nCrosstab: Dataset Source by Split:")
    print(pd.crosstab(valid_df['dataset_source'], valid_df['split']).to_string())
    print("\nCrosstab: Signer by Split:")
    print(pd.crosstab(valid_df['signer_id'], valid_df['split']).to_string())
    print("\nCrosstab: Camera View by Split:")
    print(pd.crosstab(valid_df['camera_view'], valid_df['split']).to_string())

    return df

if __name__ == '__main__':
    audit_ctc()
