"""SignBridge AI — Step 2B Canonical Experiment Pipeline.

Performs:
1. Re-extracts canonicalized hand landmark features across the ISLAN dataset
   into `datasets/processed/phase2_alphabet_canonical/`.
2. Produces `datasets/metadata/manifest_alphabet_canonical.csv` and summary JSON.
3. Rigorously verifies feature dimensions (126D + 2D mask = 128D), zero NaNs/Infs,
   and split counts (Train=232, Val=58, Test=48).
4. Trains candidate model AlphabetMLP_v2 into `checkpoints/phase2_alphabet/canonical_v2/`
   using early stopping strictly on validation loss (Signer 5).
5. Evaluates frozen candidate model on held-out test split (Signer 6) and outputs
   `checkpoints/phase2_alphabet/canonical_v2/evaluation_metrics.json`.
6. Prints comparative results against baseline.
"""

import os
import sys
import json
import time
from pathlib import Path
import numpy as np

# Ensure SignBridgeAI and src are in path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

for p in [str(WORKSPACE_ROOT), str(PROJECT_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from SignBridgeAI.src.features.extract_alphabet_features import process_alphabet_dataset
from SignBridgeAI.src.alphabet.config import StaticTrainConfig, StaticModelConfig, AugmentationConfig
from SignBridgeAI.src.alphabet.train import train_static_model
from SignBridgeAI.src.alphabet.evaluate import run_full_evaluation
from SignBridgeAI.src.alphabet.dataset import AlphabetStaticDataset


def main():
    print("=" * 80)
    print("SIGNBRIDGE AI — STEP 2B: CANONICAL FEATURE EXPERIMENT")
    print("=" * 80)

    # ---------------------------------------------------------
    # STAGE 1: FEATURE EXTRACTION
    # ---------------------------------------------------------
    manifest_csv = PROJECT_ROOT / "datasets" / "metadata" / "phase2_alphabet_manifest.csv"
    output_root = PROJECT_ROOT / "datasets" / "processed" / "phase2_alphabet_canonical"
    features_manifest_csv = PROJECT_ROOT / "datasets" / "metadata" / "manifest_alphabet_canonical.csv"
    summary_json = PROJECT_ROOT / "datasets" / "metadata" / "phase2_canonical_extraction_summary.json"

    print("\n[Stage 1] Re-extracting Canonical Features...")
    print(f"  Input Manifest:   {manifest_csv}")
    print(f"  Output Root:      {output_root}")
    print(f"  Output Manifest:  {features_manifest_csv}")
    print(f"  Extraction Mode:  canonical (in_plane_2d + robust_palm)")

    summary = process_alphabet_dataset(
        manifest_csv=manifest_csv,
        output_root=output_root,
        features_manifest_csv=features_manifest_csv,
        summary_json=summary_json,
        canonicalization_mode="canonical",
        overwrite=True,
    )

    print(f"Stage 1 Complete: {summary['statistics']['successful_extractions']} files extracted.")

    # ---------------------------------------------------------
    # STAGE 2: DATASET INTEGRITY & SPLIT VERIFICATION
    # ---------------------------------------------------------
    print("\n[Stage 2] Verifying Canonical Dataset Integrity...")
    train_ds = AlphabetStaticDataset(manifest_path=features_manifest_csv, split="train", aug_config=None)
    val_ds = AlphabetStaticDataset(manifest_path=features_manifest_csv, split="validation", aug_config=None)
    test_ds = AlphabetStaticDataset(manifest_path=features_manifest_csv, split="test", aug_config=None)

    print(f"  Train samples (Signers 1-4): {len(train_ds)} (Expected: 232)")
    print(f"  Val samples   (Signer 5):    {len(val_ds)}   (Expected: 58)")
    print(f"  Test samples  (Signer 6):    {len(test_ds)}   (Expected: 48)")

    assert len(train_ds) == 232, f"Train count mismatch: {len(train_ds)} != 232"
    assert len(val_ds) == 58, f"Val count mismatch: {len(val_ds)} != 58"
    assert len(test_ds) == 48, f"Test count mismatch: {len(test_ds)} != 48"

    # Verify feature shapes and zero NaNs/Infs
    nan_inf_count = 0
    for split_name, ds in [("train", train_ds), ("validation", val_ds), ("test", test_ds)]:
        for item in ds:
            feat = item["input"].numpy()
            assert feat.shape == (128,), f"Shape mismatch in {split_name}: {feat.shape} != (128,)"
            if np.isnan(feat).any() or np.isinf(feat).any():
                nan_inf_count += 1
    assert nan_inf_count == 0, f"Found {nan_inf_count} items with NaN or Inf!"
    print("  Integrity Check: PASSED (All shapes (128,), 0 NaNs, 0 Infs, exact split counts verified)")

    # ---------------------------------------------------------
    # STAGE 3: CANDIDATE MODEL TRAINING
    # ---------------------------------------------------------
    checkpoint_dir = PROJECT_ROOT / "checkpoints" / "phase2_alphabet" / "canonical_v2"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print("\n[Stage 3] Training Candidate Model (AlphabetMLP_v2)...")
    print(f"  Checkpoint Dir: {checkpoint_dir}")
    print("  Protocol: Strict early stopping on Signer 5 validation loss (Patience=20)")

    train_cfg = StaticTrainConfig(
        batch_size=16,
        learning_rate=0.001,
        weight_decay=0.0001,
        max_epochs=120,
        patience=20,
        seed=42,
        model_config=StaticModelConfig(),
        aug_config=AugmentationConfig(
            enable_jitter=True,
            jitter_std=0.005,
            enable_scaling=True,
            scale_range=(0.95, 1.05),
            enable_rotation=True,
            max_rotation_deg=10.0,
            enable_mirroring=False,
        ),
        checkpoint_dir=str(checkpoint_dir),
        manifest_path=str(features_manifest_csv),
        processed_dir=str(output_root),
    )

    train_res = train_static_model(train_cfg)
    print(f"Candidate Training Finished. Best Epoch: {train_res['best_epoch']}, Best Val Loss: {train_res['best_val_loss']}, Best Val Acc: {train_res['best_val_acc']}")

    # ---------------------------------------------------------
    # STAGE 4: EVALUATION & HELD-OUT TEST BENCHMARK
    # ---------------------------------------------------------
    candidate_ckpt = checkpoint_dir / "best_alphabet_mlp.pt"
    eval_metrics_path = checkpoint_dir / "evaluation_metrics.json"

    print("\n[Stage 4] Evaluating Frozen Candidate Checkpoint...")
    eval_res = run_full_evaluation(
        checkpoint_path=candidate_ckpt,
        output_path=eval_metrics_path,
        manifest_path=features_manifest_csv,
    )

    # ---------------------------------------------------------
    # STAGE 5: BASELINE VS CANDIDATE COMPARATIVE SUMMARY
    # ---------------------------------------------------------
    baseline_eval_path = PROJECT_ROOT / "checkpoints" / "phase2_alphabet" / "evaluation_metrics.json"
    with open(baseline_eval_path, "r") as f:
        baseline_eval = json.load(f)

    b_test = baseline_eval["static_evaluation"]["held_out_test_signer6"]
    c_test = eval_res["static_evaluation"]["held_out_test_signer6"]

    b_val = baseline_eval["static_evaluation"]["validation"]
    c_val = eval_res["static_evaluation"]["validation"]

    b_train = baseline_eval["static_evaluation"]["train"]
    c_train = eval_res["static_evaluation"]["train"]

    print("\n" + "=" * 80)
    print("STEP 2B EXPERIMENTAL RESULTS: BASELINE vs. CANONICAL CANDIDATE")
    print("=" * 80)
    print(f"{'Split / Metric':<30} | {'Baseline':<18} | {'Candidate (v2)':<18} | {'Difference':<12}")
    print("-" * 80)
    print(f"{'Train Top-1 Acc (Signers 1-4)':<30} | {b_train['top1_accuracy']*100:>16.2f}% | {c_train['top1_accuracy']*100:>16.2f}% | {(c_train['top1_accuracy'] - b_train['top1_accuracy'])*100:>+10.2f}%")
    print(f"{'Val Top-1 Acc   (Signer 5)':<30} | {b_val['top1_accuracy']*100:>16.2f}% | {c_val['top1_accuracy']*100:>16.2f}% | {(c_val['top1_accuracy'] - b_val['top1_accuracy'])*100:>+10.2f}%")
    print(f"{'Val Macro F1    (Signer 5)':<30} | {b_val['macro_f1']:>16.4f}  | {c_val['macro_f1']:>16.4f}  | {c_val['macro_f1'] - b_val['macro_f1']:>+10.4f}")
    print("-" * 80)
    print(f"{'Test Top-1 Acc  (Signer 6)':<30} | {b_test['top1_accuracy']*100:>16.2f}% | {c_test['top1_accuracy']*100:>16.2f}% | {(c_test['top1_accuracy'] - b_test['top1_accuracy'])*100:>+10.2f}%")
    print(f"{'Test Top-3 Acc  (Signer 6)':<30} | {b_test['top3_accuracy']*100:>16.2f}% | {c_test['top3_accuracy']*100:>16.2f}% | {(c_test['top3_accuracy'] - b_test['top3_accuracy'])*100:>+10.2f}%")
    print(f"{'Test Macro F1   (Signer 6)':<30} | {b_test['macro_f1']:>16.4f}  | {c_test['macro_f1']:>16.4f}  | {c_test['macro_f1'] - b_test['macro_f1']:>+10.4f}")
    print("=" * 80)

    # Per-class shifts
    improved = []
    degraded = []
    unchanged = []

    for cls_name, c_data in c_test["per_class"].items():
        b_data = b_test["per_class"].get(cls_name, {})
        b_f1 = b_data.get("f1_score", 0.0)
        c_f1 = c_data.get("f1_score", 0.0)
        diff = c_f1 - b_f1
        if diff > 0.05:
            improved.append((cls_name, b_f1, c_f1, diff))
        elif diff < -0.05:
            degraded.append((cls_name, b_f1, c_f1, diff))
        else:
            unchanged.append((cls_name, b_f1, c_f1, diff))

    print(f"\nPer-Class Shifts on Unseen Signer 6:")
    print(f"  Improved ({len(improved)}):  " + ", ".join([f"{c} ({d:+.2f})" for c, _, _, d in improved]))
    print(f"  Degraded ({len(degraded)}):  " + ", ".join([f"{c} ({d:+.2f})" for c, _, _, d in degraded]))
    print(f"  Unchanged ({len(unchanged)}): " + ", ".join([f"{c}" for c, _, _, _ in unchanged]))


if __name__ == "__main__":
    main()
