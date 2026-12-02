"""Evaluation and diagnostics module for Phase 2 ISL Alphanumeric Recognition."""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_WORKSPACE_ROOT = _PROJECT_ROOT.parent

for _p in [str(_WORKSPACE_ROOT), str(_PROJECT_ROOT), str(_HERE.parent)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .config import StaticModelConfig, StaticTrainConfig, DEFAULT_CHECKPOINT_DIR, PROJECT_ROOT
    from .dataset import AlphabetStaticDataset
    from .labels import STATIC_CLASSES, NUM_STATIC_CLASSES, static_index_to_label
    from .model import AlphabetMLP
    from .dynamic_baseline import DynamicTrajectoryClassifier
except (ImportError, ValueError):
    try:
        from src.alphabet.config import StaticModelConfig, StaticTrainConfig, DEFAULT_CHECKPOINT_DIR, PROJECT_ROOT
        from src.alphabet.dataset import AlphabetStaticDataset
        from src.alphabet.labels import STATIC_CLASSES, NUM_STATIC_CLASSES, static_index_to_label
        from src.alphabet.model import AlphabetMLP
        from src.alphabet.dynamic_baseline import DynamicTrajectoryClassifier
    except (ImportError, ValueError):
        from SignBridgeAI.src.alphabet.config import StaticModelConfig, StaticTrainConfig, DEFAULT_CHECKPOINT_DIR, PROJECT_ROOT
        from SignBridgeAI.src.alphabet.dataset import AlphabetStaticDataset
        from SignBridgeAI.src.alphabet.labels import STATIC_CLASSES, NUM_STATIC_CLASSES, static_index_to_label
        from SignBridgeAI.src.alphabet.model import AlphabetMLP
        from SignBridgeAI.src.alphabet.dynamic_baseline import DynamicTrajectoryClassifier


def evaluate_split_metrics(
    model: nn.Module,
    dataset: AlphabetStaticDataset,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute detailed evaluation metrics on a given dataset split."""
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

    all_preds = []
    all_targets = []
    all_probs = []
    top3_correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            inputs = batch["input"].to(device)
            targets = batch["label_idx"].to(device)

            logits = model(inputs)
            probs = torch.softmax(logits, dim=-1)

            preds = torch.argmax(logits, dim=-1)
            _, top3_indices = torch.topk(logits, k=min(3, logits.size(-1)), dim=-1)

            for i in range(targets.size(0)):
                if targets[i] in top3_indices[i]:
                    top3_correct += 1

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            total += inputs.size(0)

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    probs_arr = np.array(all_probs)

    top1_acc = float((y_true == y_pred).sum() / max(total, 1))
    top3_acc = float(top3_correct / max(total, 1))

    # Identify classes actually present in this split
    present_classes = sorted(list(set(y_true)))
    present_labels = [static_index_to_label(idx) for idx in present_classes]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=present_classes,
        average=None,
        zero_division=0,
    )

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=present_classes,
        average="macro",
        zero_division=0,
    )

    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=present_classes,
        average="weighted",
        zero_division=0,
    )

    # Per-class metrics
    per_class = {}
    for idx, cls_idx in enumerate(present_classes):
        lbl = static_index_to_label(cls_idx)
        per_class[lbl] = {
            "class_index": int(cls_idx),
            "support": int(support[idx]),
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "f1_score": round(float(f1[idx]), 4),
        }

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=present_classes)

    # Confidence distribution
    max_confidences = probs_arr.max(axis=-1)
    conf_stats = {
        "mean_confidence": round(float(np.mean(max_confidences)), 4),
        "median_confidence": round(float(np.median(max_confidences)), 4),
        "min_confidence": round(float(np.min(max_confidences)), 4),
        "max_confidence": round(float(np.max(max_confidences)), 4),
        "std_confidence": round(float(np.std(max_confidences)), 4),
    }

    return {
        "total_samples": total,
        "num_classes_in_split": len(present_classes),
        "top1_accuracy": round(top1_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": present_labels,
        "confidence_stats": conf_stats,
    }


def run_full_evaluation(
    checkpoint_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute end-to-end evaluation across train, val, and held-out test splits."""
    ckpt_path = Path(checkpoint_path) if checkpoint_path else (DEFAULT_CHECKPOINT_DIR / "best_alphabet_mlp.pt")
    out_path = Path(output_path) if output_path else (DEFAULT_CHECKPOINT_DIR / "evaluation_metrics.json")
    m_path = Path(manifest_path) if manifest_path else None

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 2 Evaluation] Loading Checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = StaticModelConfig.from_dict(ckpt.get("model_config", {}))
    model = AlphabetMLP(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load datasets
    train_ds = AlphabetStaticDataset(manifest_path=m_path, split="train", aug_config=None)
    val_ds = AlphabetStaticDataset(manifest_path=m_path, split="validation", aug_config=None)
    test_ds = AlphabetStaticDataset(manifest_path=m_path, split="test", aug_config=None)

    print("\n--- Evaluating Static Classifier ---")
    train_metrics = evaluate_split_metrics(model, train_ds, device)
    val_metrics = evaluate_split_metrics(model, val_ds, device)
    test_metrics = evaluate_split_metrics(model, test_ds, device)

    print(f"Train Split (Signers 1-4, N={train_metrics['total_samples']}): Top-1 Acc = {train_metrics['top1_accuracy']:.4f}, Top-3 Acc = {train_metrics['top3_accuracy']:.4f}")
    print(f"Val Split   (Signer 5,     N={val_metrics['total_samples']}): Top-1 Acc = {val_metrics['top1_accuracy']:.4f}, Top-3 Acc = {val_metrics['top3_accuracy']:.4f}, Macro-F1 = {val_metrics['macro_f1']:.4f}")
    print(f"Test Split  (Signer 6,     N={test_metrics['total_samples']}): Top-1 Acc = {test_metrics['top1_accuracy']:.4f}, Top-3 Acc = {test_metrics['top3_accuracy']:.4f}, Macro-F1 = {test_metrics['macro_f1']:.4f}")

    # Evaluate Dynamic J/Z Baseline
    print("\n--- Evaluating Dynamic J/Z Trajectory Baseline (DTW) ---")
    dtw_classifier = DynamicTrajectoryClassifier()
    dtw_classifier.fit_from_manifest(manifest_path=m_path, split="train")
    dyn_val = dtw_classifier.evaluate_split(manifest_path=m_path, split="validation")
    dyn_test = dtw_classifier.evaluate_split(manifest_path=m_path, split="test")

    print(f"Dynamic Val  (Signer 5, N={dyn_val['total_samples']}): Accuracy = {dyn_val['accuracy']:.4f} ({dyn_val['correct_predictions']}/{dyn_val['total_samples']})")
    print(f"Dynamic Test (Signer 6, N={dyn_test['total_samples']}): Accuracy = {dyn_test['accuracy']:.4f} ({dyn_test['correct_predictions']}/{dyn_test['total_samples']})")

    # Combine into full report
    full_eval = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt.get("epoch"),
        "best_val_loss_at_train": ckpt.get("best_val_loss"),
        "static_evaluation": {
            "train": train_metrics,
            "validation": val_metrics,
            "held_out_test_signer6": test_metrics,
        },
        "dynamic_evaluation": {
            "validation_signer5": dyn_val,
            "held_out_test_signer6": dyn_test,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(full_eval, f, indent=2)

    print(f"\n[Phase 2 Evaluation] Complete evaluation report saved to: {out_path}")
    return full_eval


if __name__ == "__main__":
    run_full_evaluation()
