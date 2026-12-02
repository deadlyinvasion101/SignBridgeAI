import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
df = pd.read_csv(project_root / 'logs' / 'stage_a_qualitative_predictions.csv')

print(f"Total evaluated samples: {len(df)}")
exacts = df[df['exact_match'] == True]
print(f"Exact Matches: {len(exacts)} / {len(df)}")
for _, r in exacts.iterrows():
    print(f"  [{r['split'].upper():5s}] {r['sample_id']:42s} | REF: {r['ref_gloss']:30s} | PRED: {r['pred_gloss']}")

print("\n--- Val & Test Predictions (Sample) ---")
val_test = df[df['split'].isin(['val', 'test'])].sample(n=15, random_state=42)
for _, r in val_test.iterrows():
    print(f"  [{r['split'].upper():5s}] {r['sample_id']:42s} (ED={r['edit_distance']}, Conf={r['confidence']:.2f})")
    print(f"         REF:  '{r['ref_gloss']}'")
    print(f"         PRED: '{r['pred_gloss']}'")
