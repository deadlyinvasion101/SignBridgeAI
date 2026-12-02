"""SignBridge AI — Comprehensive Model Evaluation & Diagnostic Suite.

Evaluates trained checkpoint on held-out test set (95 videos), computing:
- Top-1 and Top-3 accuracy
- Per-class precision, recall, and F1 scores
- High-resolution annotated confusion matrix visualization
- JSON & CSV diagnostic reports
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import torch
import yaml

_this_dir = Path(__file__).resolve().parent
_project_root = _this_dir.parent.parent
_workspace_root = _project_root.parent
for _p in [str(_this_dir), str(_project_root), str(_workspace_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from SignBridgeAI.src.data.dataset import SignSequenceDataset
    from SignBridgeAI.src.models import build_model
except ImportError:
    from ..data.dataset import SignSequenceDataset
    from ..models import build_model


def plot_confusion_matrix(cm: np.ndarray, class_names: list, out_path: Path):
    """Plot and save publication-quality confusion matrix."""
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="SignBridge AI — Confusion Matrix on Test Set (95 Videos)",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                ax.text(
                    j,
                    i,
                    format(val, "d"),
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=9,
                )

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


@torch.no_grad()
def evaluate_model(checkpoint_path: Path, config_path: Path):
    """Run full evaluation suite."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Device: {device}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    project_root = config_path.resolve().parent.parent
    logs_dir = project_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    manifest_features_path = project_root / "datasets" / "metadata" / "manifest_features.csv"
    processed_dir = project_root / "datasets" / "processed" / "pilot25"

    test_ds = SignSequenceDataset(manifest_features_path, processed_dir, split="test", augment=False)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=32, shuffle=False)

    # Class ID to name mapping
    class_map = {s["id"]: s["label"] for s in cfg.get("signs", [])}
    class_names = [class_map.get(i, f"Class {i}") for i in range(len(class_map))]

    print(f"Loaded {len(test_ds)} test sequences across {len(class_names)} classes.")

    # Load model
    model = build_model(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds = []
    all_targets = []
    top3_correct = 0
    total = 0

    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)

        # Top-1
        preds = logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_targets.extend(y.cpu().numpy().tolist())

        # Top-3
        _, top3_indices = logits.topk(min(3, logits.size(-1)), dim=-1)
        for target, pred_k in zip(y, top3_indices):
            if target in pred_k:
                top3_correct += 1

        total += x.size(0)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    top1_acc = (all_preds == all_targets).mean() * 100.0
    top3_acc = (top3_correct / total) * 100.0

    print("=" * 65)
    print("       SignBridge AI — Test Set Evaluation Results")
    print("=" * 65)
    print(f"Total Test Samples: {total}")
    print(f"Top-1 Accuracy:     {top1_acc:.2f}% ({sum(all_preds == all_targets)} / {total})")
    print(f"Top-3 Accuracy:     {top3_acc:.2f}% ({top3_correct} / {total})")
    print("=" * 65)

    # Scikit-learn classification report
    unique_targets = sorted(list(set(all_targets) | set(all_preds)))
    target_names = [class_names[i] for i in unique_targets]
    report_dict = classification_report(
        all_targets, all_preds, labels=unique_targets, target_names=target_names, output_dict=True, zero_division=0
    )
    report_str = classification_report(
        all_targets, all_preds, labels=unique_targets, target_names=target_names, zero_division=0
    )
    print("\nDetailed Per-Class Breakdown:\n")
    print(report_str)

    # Save report JSON
    report_json_path = logs_dir / "test_evaluation_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "top1_accuracy": top1_acc,
                "top3_accuracy": top3_acc,
                "total_samples": total,
                "classification_report": report_dict,
            },
            f,
            indent=2,
        )

    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(len(class_names))))
    cm_path = logs_dir / "confusion_matrix.png"
    plot_confusion_matrix(cm, class_names, cm_path)
    print(f"Confusion Matrix saved: {cm_path}")
    print(f"Diagnostic Report saved: {report_json_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="SignBridgeAI/checkpoints/bilstm_best.pt",
        help="Path to trained checkpoint .pt file",
    )
    parser.add_argument(
        "--config",
        default="SignBridgeAI/configs/pilot25.yaml",
        help="Path to experiment config YAML",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent.parent

    def resolve_path(p_str: str) -> Path:
        p = Path(p_str)
        if p.is_absolute():
            return p
        if (Path.cwd() / p).exists():
            return (Path.cwd() / p).resolve()
        return (project_root / p).resolve()

    checkpoint_path = resolve_path(args.checkpoint)
    config_path = resolve_path(args.config)

    evaluate_model(checkpoint_path, config_path)


if __name__ == "__main__":
    main()
