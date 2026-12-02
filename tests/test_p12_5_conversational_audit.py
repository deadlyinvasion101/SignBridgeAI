"""Tests for Phase 12.5 Conversational Extraction & Training Readiness Audit."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

project_root = Path(__file__).resolve().parent.parent

def test_p12_5_manifest_and_feature_counts():
    manifest_p = project_root / 'datasets' / 'metadata' / 'conversational_manifest.csv'
    assert manifest_p.exists(), "conversational_manifest.csv must exist"
    df = pd.read_csv(manifest_p)
    assert len(df) >= 800, f"Expected >= 800 samples in manifest, got {len(df)}"
    
    # Check physical .npy files
    proc_dir = project_root / 'datasets' / 'processed' / 'conversational'
    all_npy = list(proc_dir.glob("*.npy"))
    assert len(all_npy) == len(df), f"Mismatch between manifest ({len(df)}) and disk npy count ({len(all_npy)})"

def test_p12_5_signer_disjointness_and_view_cogrouping():
    manifest_p = project_root / 'datasets' / 'metadata' / 'conversational_manifest.csv'
    df = pd.read_csv(manifest_p)
    
    # ISL-CSLTR Signer Disjointness
    csltr_df = df[df['dataset_source'] == 'isl_csltr']
    assert set(csltr_df[csltr_df['signer_id'] == 'signer_07_native_deaf']['split']) == {'test'}
    assert set(csltr_df[csltr_df['signer_id'] == 'signer_06_volunteer']['split']) == {'val'}
    s1_5 = [f"signer_{i:02d}_volunteer" for i in range(2, 6)] + ['signer_01_native_deaf']
    assert set(csltr_df[csltr_df['signer_id'].isin(s1_5)]['split']) == {'train'}
    
    # ISLVT Multi-view co-grouping
    islvt_df = df[df['dataset_source'] == 'islvt']
    leaked = islvt_df.groupby('sentence_id')['split'].nunique()
    assert (leaked > 1).sum() == 0, "ISLVT views leaked across splits!"

def test_p12_5_ctc_feasibility_check_logic():
    import sys
    sys.path.insert(0, str(project_root / 'scripts'))
    from full_conversational_extractor_p12_5 import check_ctc_feasibility
    
    # Test valid sequence
    res1 = check_ctc_feasibility(T_frames=20, gloss_tokens=['HELLO', 'HOW', 'ARE', 'YOU'])
    assert res1['valid_stride2'] is True
    assert res1['valid_stride1'] is True
    assert res1['adjacent_repeats'] == 0
    assert res1['min_required_frames'] == 4
    
    # Test sequence with adjacent repeats
    res2 = check_ctc_feasibility(T_frames=10, gloss_tokens=['NO', 'NO', 'WAIT'])
    assert res2['adjacent_repeats'] == 1
    assert res2['min_required_frames'] == 4  # 3 tokens + 1 repeat
    
    # Test invalid short sequence (e.g. 6 frames for 7 tokens)
    res3 = check_ctc_feasibility(T_frames=6, gloss_tokens=['A', 'B', 'C', 'D', 'E', 'F', 'G'])
    assert res3['valid_stride2'] is False
    assert res3['valid_stride1'] is False

def test_p12_5_production_checkpoints_untouched():
    ck1 = project_root / 'checkpoints' / 'best.pt'
    ck2 = project_root / 'checkpoints' / 'phase2_alphabet' / 'best_alphabet_mlp.pt'
    assert ck1.exists()
    assert ck2.exists()
    assert ck1.stat().st_size == 30407302
    assert ck2.stat().st_size == 267862
