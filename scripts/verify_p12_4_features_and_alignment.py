"""SignBridge AI — Phase 12.4 Verification of Extracted Features, Linguistic Alignment & Dataset Integrity."""

import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import torch

project_root = Path(__file__).resolve().parent.parent

def verify_all():
    print("=================================================================")
    print("SignBridge AI — Phase 12.4 Verification Suite")
    print("=================================================================")
    
    manifest_p = project_root / 'datasets' / 'metadata' / 'conversational_manifest.csv'
    if not manifest_p.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_p}")
    
    df = pd.read_csv(manifest_p)
    print(f"Total samples in conversational manifest: {len(df)}")
    
    # 1. Feature Arrays Verification
    proc_dir = project_root / 'datasets' / 'processed' / 'conversational'
    all_npy = list(proc_dir.glob("*.npy"))
    print(f"Total .npy feature arrays on disk: {len(all_npy)}")
    
    assert len(df) == len(all_npy), f"Manifest count {len(df)} != disk npy count {len(all_npy)}"
    
    shapes = []
    spatial_stds = []
    vel_means = []
    nans = 0
    infs = 0
    dim_errs = 0
    
    for idx, r in df.iterrows():
        fpath = project_root / 'datasets' / r['feature_path']
        assert fpath.exists(), f"File missing: {fpath}"
        arr = np.load(fpath)
        
        if np.isnan(arr).any(): nans += 1
        if np.isinf(arr).any(): infs += 1
        if arr.ndim != 2 or arr.shape[1] != 300: dim_errs += 1
        
        shapes.append(arr.shape[0])
        spatial_stds.append(float(arr[:, :150].std()))
        vel_means.append(float(np.abs(arr[:, 150:]).mean()))
    
    print("\n--- 1. 300-D Face-Free Feature Safeguards ---")
    print(f"Verified files: {len(shapes)}")
    print(f"NaNs: {nans}, Infs: {infs}, Shape errors: {dim_errs}")
    print(f"Frames range: min={min(shapes)}, max={max(shapes)}, median={np.median(shapes):.1f}, mean={np.mean(shapes):.1f}")
    print(f"Spatial Std range: min={min(spatial_stds):.4f}, max={max(spatial_stds):.4f}, mean={np.mean(spatial_stds):.4f}")
    print(f"Velocity magnitude: mean={np.mean(vel_means):.4f}")
    
    assert nans == 0 and infs == 0 and dim_errs == 0, "Corrupt feature arrays detected!"
    
    # 2. Partition & Signer Disjointness
    print("\n--- 2. Partition & Signer Disjointness ---")
    print(f"Split breakdown:\n{df['split'].value_counts().to_string()}")
    
    # Signer-split matrix for CSLTR
    csltr_df = df[df['dataset_source'] == 'isl_csltr']
    print(f"\nISL-CSLTR Signer Distribution across Splits:")
    csltr_cross = pd.crosstab(csltr_df['signer_id'], csltr_df['split'])
    print(csltr_cross.to_string())
    
    # Ensure Signer 7 is ONLY in test
    s7_splits = set(csltr_df[csltr_df['signer_id'] == 'signer_07_native_deaf']['split'])
    assert s7_splits == {'test'}, f"Signer 7 leaked outside test: {s7_splits}"
    
    # Ensure Signer 6 is ONLY in val
    s6_splits = set(csltr_df[csltr_df['signer_id'] == 'signer_06_volunteer']['split'])
    assert s6_splits == {'val'}, f"Signer 6 leaked outside val: {s6_splits}"
    
    # Ensure Signers 1-5 are ONLY in train
    s1_5 = [f"signer_{i:02d}_volunteer" for i in range(2, 6)] + ['signer_01_native_deaf']
    s1_5_splits = set(csltr_df[csltr_df['signer_id'].isin(s1_5)]['split'])
    assert s1_5_splits == {'train'}, f"Signers 1-5 leaked outside train: {s1_5_splits}"
    print(">> ISL-CSLTR Signer Disjointness: STRICTLY SATISFIED (Signer 7 test-only, Signer 6 val-only, Signers 1-5 train-only).")
    
    # ISLVT Multi-view co-grouping
    islvt_df = df[df['dataset_source'] == 'islvt']
    islvt_leaks = islvt_df.groupby('sentence_id')['split'].nunique()
    multi_split_sents = islvt_leaks[islvt_leaks > 1]
    assert len(multi_split_sents) == 0, f"ISLVT views leaked across splits: {multi_split_sents}"
    print(f">> ISLVT View Co-Grouping: STRICTLY SATISFIED (0 sentences partitioned across multiple splits).")
    
    # 3. Linguistic Vocabulary & OOV Alignment
    print("\n--- 3. Linguistic Vocabularies & OOV Coverage ---")
    v_dir = project_root / 'datasets' / 'metadata' / 'vocabularies'
    with open(v_dir / 'conversational_train_gloss_vocab.json', 'r', encoding='utf-8') as f:
        gloss_data = json.load(f)
    with open(v_dir / 'conversational_train_english_vocab.json', 'r', encoding='utf-8') as f:
        eng_data = json.load(f)
        
    gloss_vocab = gloss_data.get('token_to_id', gloss_data.get('stoi', {}))
    eng_vocab = eng_data.get('token_to_id', eng_data.get('stoi', {}))
    print(f"Master Train Gloss Vocabulary: {len(gloss_vocab)} tokens")
    print(f"Master Train English Vocabulary: {len(eng_vocab)} words")
    
    # Tokenizer helper
    def clean_tokens(text):
        if not isinstance(text, str): return []
        cleaned = re.sub(r'[^a-zA-Z0-9\s]', ' ', text).strip()
        return [tok.upper() for tok in cleaned.split() if tok]

    # Verify train split alignment
    train_df = df[df['split'] == 'train']
    train_gloss_tokens = set()
    for g in train_df['isl_gloss']:
        train_gloss_tokens.update(clean_tokens(g))
    
    unseen_in_train = [t for t in train_gloss_tokens if t not in gloss_vocab]
    print(f"Manifest Train-split gloss tokens unseen in Master Train Gloss Vocab: {len(unseen_in_train)}")
    assert len(unseen_in_train) == 0, f"Train tokens missing from vocab: {unseen_in_train}"
    print(">> 100.0% of Train manifest gloss tokens exist in Master Train Vocab.")
    
    # Check Val & Test OOV
    val_tokens = set()
    for g in df[df['split'] == 'val']['isl_gloss']:
        val_tokens.update(clean_tokens(g))
    val_oov = [t for t in val_tokens if t not in gloss_vocab]
    
    test_tokens = set()
    for g in df[df['split'] == 'test']['isl_gloss']:
        test_tokens.update(clean_tokens(g))
    test_oov = [t for t in test_tokens if t not in gloss_vocab]
    
    print(f"Val split gloss tokens: {len(val_tokens)}, OOV: {len(val_oov)} ({len(val_oov)/max(1, len(val_tokens))*100:.1f}%)")
    print(f"Test split gloss tokens: {len(test_tokens)}, OOV: {len(test_oov)} ({len(test_oov)/max(1, len(test_tokens))*100:.1f}%)")
    
    # 4. Stage A (Visual -> Gloss CTC) and Stage B (Gloss -> English) readiness
    print("\n--- 4. Stage A & Stage B Training Readiness ---")
    ctc_violations = []
    for idx, r in df.iterrows():
        n_toks = len(clean_tokens(r['isl_gloss']))
        frames = r['frame_count']
        if frames // 2 < n_toks:
            ctc_violations.append((r['sample_id'], frames, n_toks))
    print(f"CTC length constraint violations (frames//2 >= gloss_tokens): {len(ctc_violations)}")
    assert len(ctc_violations) == 0, f"CTC violations found: {ctc_violations}"
    print(">> Stage A CTC sequence-length feasibility: 100% SATISFIED.")
    
    # 5. Dataset / DataLoader Collation Check
    print("\n--- 5. PyTorch DataLoader Integration Check ---")
    import sys
    sys.path.insert(0, str(project_root))
    from src.conversational.dataset import ConversationalPilotDataset, collate_conversational_pilot
    
    ds_train = ConversationalPilotDataset(manifest_path=str(manifest_p), split="train")
    ds_val = ConversationalPilotDataset(manifest_path=str(manifest_p), split="val")
    ds_test = ConversationalPilotDataset(manifest_path=str(manifest_p), split="test")
    
    print(f"ConversationalPilotDataset splits: train={len(ds_train)}, val={len(ds_val)}, test={len(ds_test)}")
    assert len(ds_train) == 87
    assert len(ds_val) == 14
    assert len(ds_test) == 16
    
    loader = torch.utils.data.DataLoader(ds_train, batch_size=4, shuffle=True, collate_fn=collate_conversational_pilot)
    batch = next(iter(loader))
    print(f"Sample train batch shapes:")
    print(f"  features: {batch['features'].shape}")
    print(f"  feature_lengths: {batch['lengths']}")
    print(f"  gloss_ids: {batch['gloss_ids'].shape}")
    print(f"  gloss_lengths: {batch['gloss_lengths']}")
    print(f"  text_ids: {batch['text_ids'].shape}")
    print(f"  text_lengths: {batch['text_lengths']}")
    print(f"  camera_views: {batch['camera_views']}")
    
    print("\n=================================================================")
    print("ALL PHASE 12.4 VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("=================================================================")
    return True

if __name__ == '__main__':
    verify_all()
