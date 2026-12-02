"""Training pipeline for Phase 2 ISL Alphanumeric Recognition models."""

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_WORKSPACE_ROOT = _PROJECT_ROOT.parent

for _p in [str(_WORKSPACE_ROOT), str(_PROJECT_ROOT), str(_HERE.parent)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .config import StaticTrainConfig, DEFAULT_CHECKPOINT_DIR, PROJECT_ROOT
    from .dataset import AlphabetStaticDataset, create_alphabet_dataloaders
    from .labels import STATIC_CLASSES, NUM_STATIC_CLASSES, STATIC_LABEL_TO_IDX
    from .model import AlphabetMLP, LinearBaselineClassifier
except (ImportError, ValueError):
    try:
        from src.alphabet.config import StaticTrainConfig, DEFAULT_CHECKPOINT_DIR, PROJECT_ROOT
        from src.alphabet.dataset import AlphabetStaticDataset, create_alphabet_dataloaders
        from src.alphabet.labels import STATIC_CLASSES, NUM_STATIC_CLASSES, STATIC_LABEL_TO_IDX
        from src.alphabet.model import AlphabetMLP, LinearBaselineClassifier
    except (ImportError, ValueError):
        from SignBridgeAI.src.alphabet.config import StaticTrainConfig, DEFAULT_CHECKPOINT_DIR, PROJECT_ROOT
        from SignBridgeAI.src.alphabet.dataset import AlphabetStaticDataset, create_alphabet_dataloaders
        from SignBridgeAI.src.alphabet.labels import STATIC_CLASSES, NUM_STATIC_CLASSES, STATIC_LABEL_TO_IDX
        from SignBridgeAI.src.alphabet.model import AlphabetMLP, LinearBaselineClassifier


def set_seed(seed: int = 42):
    """Ensure strict deterministic reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Execute one training epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        inputs = batch["input"].to(device)
        targets = batch["label_idx"].to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()

        # Gradient clipping to prevent instability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        preds = torch.argmax(logits, dim=-1)
        correct += (preds == targets).sum().item()
        total += inputs.size(0)

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Evaluate model on a dataset split, returning (loss, top1_acc, top3_acc)."""
    model.eval()
    total_loss = 0.0
    top1_correct = 0
    top3_correct = 0
    total = 0

    for batch in loader:
        inputs = batch["input"].to(device)
        targets = batch["label_idx"].to(device)

        logits = model(inputs)
        loss = criterion(logits, targets)

        total_loss += loss.item() * inputs.size(0)

        # Top-1
        preds = torch.argmax(logits, dim=-1)
        top1_correct += (preds == targets).sum().item()

        # Top-3
        _, top3_indices = torch.topk(logits, k=min(3, logits.size(-1)), dim=-1)
        for i in range(targets.size(0)):
            if targets[i] in top3_indices[i]:
                top3_correct += 1

        total += inputs.size(0)

    avg_loss = total_loss / max(total, 1)
    top1_acc = top1_correct / max(total, 1)
    top3_acc = top3_correct / max(total, 1)
    return avg_loss, top1_acc, top3_acc


def train_static_model(config: Optional[StaticTrainConfig] = None) -> Dict[str, Any]:
    """Train the AlphabetMLP model and Scikit-Learn baseline.

    Saves best checkpoint to checkpoints/phase2_alphabet/best_alphabet_mlp.pt based
    strictly on validation loss. Never uses the held-out test split for training or stopping.
    """
    if config is None:
        config = StaticTrainConfig()

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Phase 2 Training] Initializing Static Model Training on {device}")
    print(f"[Phase 2 Training] Checkpoint Directory: {checkpoint_dir}")

    # Create DataLoaders
    train_loader, val_loader, test_loader = create_alphabet_dataloaders(config)
    print(
        f"[Phase 2 Training] Dataset Splits: Train={len(train_loader.dataset)} (Signers 1-4), "
        f"Val={len(val_loader.dataset)} (Signer 5), Test={len(test_loader.dataset)} (Signer 6)"
    )

    # 1. Train Scikit-Learn Baseline for reference
    print("\n--- Training Linear Baseline (Logistic Regression) ---")
    train_feats = []
    train_labels = []
    for item in train_loader.dataset:
        train_feats.append(item["input"].numpy())
        train_labels.append(item["label_idx"].item())
    X_train = np.stack(train_feats, axis=0)
    y_train = np.array(train_labels, dtype=np.int64)

    val_feats = []
    val_labels = []
    for item in val_loader.dataset:
        val_feats.append(item["input"].numpy())
        val_labels.append(item["label_idx"].item())
    X_val = np.stack(val_feats, axis=0)
    y_val = np.array(val_labels, dtype=np.int64)

    linear_model = LinearBaselineClassifier(model_type="logistic_regression", seed=config.seed)
    linear_model.fit(X_train, y_train)
    train_score = linear_model.score(X_train, y_train)
    val_score = linear_model.score(X_val, y_val)
    print(f"Linear Baseline: Train Acc = {train_score:.4f}, Val Acc = {val_score:.4f}")

    # 2. Train AlphabetMLP
    print("\n--- Training Regularized AlphabetMLP ---")
    model = AlphabetMLP(config.model_config).to(device)
    print(f"AlphabetMLP Parameters: {model.total_parameters:,} (all trainable)")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.max_epochs,
        eta_min=config.min_lr,
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0

    history: List[Dict[str, Any]] = []
    best_checkpoint_path = checkpoint_dir / "best_alphabet_mlp.pt"

    start_time = time.time()
    for epoch in range(1, config.max_epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_top3 = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_top1_acc": round(val_acc, 4),
            "val_top3_acc": round(val_top3, 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
        })

        if epoch % 10 == 0 or epoch == 1 or val_loss < best_val_loss:
            print(
                f"Epoch {epoch:03d}/{config.max_epochs:03d} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Top1: {val_acc:.4f}, Top3: {val_top3:.4f}"
            )

        # Early stopping logic strictly on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0

            # Save checkpoint
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "model_config": config.model_config.to_dict(),
                    "train_config": config.to_dict(),
                    "best_val_loss": best_val_loss,
                    "best_val_acc": best_val_acc,
                    "val_top3_acc": val_top3,
                    "static_classes": list(STATIC_CLASSES),
                    "static_label_to_idx": STATIC_LABEL_TO_IDX,
                    "seed": config.seed,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                best_checkpoint_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"[Phase 2 Training] Early stopping triggered at epoch {epoch} (best epoch: {best_epoch})")
                break

    elapsed = time.time() - start_time
    print(f"\n[Phase 2 Training] Finished in {elapsed:.2f}s. Best Epoch: {best_epoch}, Best Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.4f}")

    # Save training history
    history_file = checkpoint_dir / "training_history.json"
    with open(history_file, "w") as f:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_val_loss": round(best_val_loss, 4),
                "best_val_acc": round(best_val_acc, 4),
                "total_epochs_trained": len(history),
                "elapsed_time_sec": round(elapsed, 2),
                "linear_baseline_train_acc": round(train_score, 4),
                "linear_baseline_val_acc": round(val_score, 4),
                "history": history,
            },
            f,
            indent=2,
        )

    return {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(best_val_acc, 4),
        "linear_baseline_val_acc": round(val_score, 4),
        "checkpoint_path": str(best_checkpoint_path),
        "history_path": str(history_file),
    }


if __name__ == "__main__":
    train_static_model()
