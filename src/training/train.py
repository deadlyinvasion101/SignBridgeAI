"""SignBridge AI — Model Training Pipeline (CUDA Accelerated).

Trains the BiLSTM + Additive Attention sequence model on isolated ISL landmark data.
Automatically leverages the NVIDIA RTX 4050 Laptop GPU when available.

Usage:
    python SignBridgeAI/src/training/train.py --config SignBridgeAI/configs/pilot25.yaml
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
import yaml

# Ensure project root is in sys.path
_this_dir = Path(__file__).resolve().parent
_project_root = _this_dir.parent.parent
_workspace_root = _project_root.parent
for _p in [str(_this_dir), str(_project_root), str(_workspace_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from SignBridgeAI.src.data.dataset import create_dataloaders
    from SignBridgeAI.src.models import build_model
except ImportError:
    from ..data.dataset import create_dataloaders
    from ..models import build_model


def set_seed(seed: int = 42):
    """Ensure reproducibility across runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Execute one training epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()

        # Gradient clipping to prevent exploding gradients in recurrent networks
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += x.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = (correct / max(total, 1)) * 100.0
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Execute evaluation over a dataset split."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits, _ = model(x)
        loss = criterion(logits, y)

        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += x.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = (correct / max(total, 1)) * 100.0
    return epoch_loss, epoch_acc


def plot_curves(history: Dict[str, list], out_path: Path):
    """Plot and save Loss and Accuracy progression curves."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss plot
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", color="#ff7f0e", linewidth=2, linestyle="--")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss (CrossEntropy)", fontsize=12)
    ax1.set_title("Training & Validation Loss", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=11)

    # Accuracy plot
    ax2.plot(epochs, history["train_acc"], label="Train Acc (%)", color="#2ca02c", linewidth=2)
    ax2.plot(epochs, history["val_acc"], label="Val Acc (%)", color="#d62728", linewidth=2, linestyle="--")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Training & Validation Accuracy", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_pipeline(config_path: Path):
    """Run full training and evaluation workflow."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    project_root = config_path.resolve().parent.parent

    # Setup directories
    checkpoints_dir = project_root / "checkpoints"
    logs_dir = project_root / "logs"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    training_cfg = cfg.get("training", {})
    seed = int(training_cfg.get("seed", 42))
    set_seed(seed)

    # Detect compute hardware
    device_name = training_cfg.get("device", "auto")
    if device_name == "auto" or device_name == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    print("=" * 65)
    print("       SignBridge AI — Neural Model Training Pipeline")
    print("=" * 65)
    print(f"Device:           {device}")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU Hardware:     {gpu_name} ({vram_gb:.1f} GB VRAM)")
    print(f"Architecture:     {cfg.get('model', {}).get('architecture', 'bilstm_attention')}")
    print(f"Batch Size:       {training_cfg.get('batch_size', 32)}")
    print(f"Max Epochs:       {training_cfg.get('max_epochs', 150)}")
    print(f"Early Stopping:   Patience={training_cfg.get('early_stopping_patience', 15)}")
    print("=" * 65)

    # Resolve dataset paths
    manifest_features_path = project_root / "datasets" / "metadata" / "manifest_features.csv"
    processed_dir = project_root / "datasets" / "processed" / "pilot25"

    batch_size = int(training_cfg.get("batch_size", 32))
    train_loader, val_loader, test_loader = create_dataloaders(
        manifest_path=manifest_features_path,
        processed_dir=processed_dir,
        batch_size=batch_size,
        augment_train=cfg.get("augmentation", {}).get("enabled", True),
        seed=seed,
    )

    print(f"\nSamples Loaded:   Train={len(train_loader.dataset)} | Val={len(val_loader.dataset)} | Test={len(test_loader.dataset)}")

    # Instantiate model
    model = build_model(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable Params: {total_params:,}")

    # Loss, Optimizer & Scheduler
    lr = float(training_cfg.get("learning_rate", 0.001))
    weight_decay = float(training_cfg.get("weight_decay", 0.01))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler_patience = int(training_cfg.get("scheduler_patience", 5))
    scheduler_factor = float(training_cfg.get("scheduler_factor", 0.5))
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=scheduler_factor, patience=scheduler_patience, min_lr=1e-5
    )

    max_epochs = int(training_cfg.get("max_epochs", 150))
    patience = int(training_cfg.get("early_stopping_patience", 15))

    best_val_acc = -1.0
    best_epoch = 0
    patience_counter = 0

    best_model_path = checkpoints_dir / "bilstm_best.pt"
    history_csv_path = logs_dir / "training_history.csv"
    curves_png_path = logs_dir / "training_curves.png"

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    start_time = time.time()
    print("\nStarting training loop...")
    print("-" * 65)
    print(f"{'Epoch':^7} | {'Train Loss':^11} | {'Train Acc':^10} | {'Val Loss':^9} | {'Val Acc':^9} | {'LR':^9}")
    print("-" * 65)

    for epoch in range(1, max_epochs + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc = evaluate_epoch(model, val_loader, criterion, device)

        curr_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(v_acc)

        history["epoch"].append(epoch)
        history["train_loss"].append(t_loss)
        history["train_acc"].append(t_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)
        history["lr"].append(curr_lr)

        improved = False
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_epoch = epoch
            patience_counter = 0
            improved = True
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": v_acc,
                    "val_loss": v_loss,
                    "config": cfg,
                },
                best_model_path,
            )
        else:
            patience_counter += 1

        marker = "★ (BEST)" if improved else ""
        if epoch % 5 == 0 or improved or epoch == 1:
            print(f"{epoch:^7d} | {t_loss:^11.4f} | {t_acc:^9.1f}% | {v_loss:^9.4f} | {v_acc:^8.1f}% | {curr_lr:^9.6f} {marker}")

        if patience_counter >= patience:
            print("-" * 65)
            print(f"Early stopping triggered at Epoch {epoch} (No validation improvement for {patience} epochs).")
            break

    elapsed_sec = time.time() - start_time
    print("-" * 65)
    print(f"Training completed in {elapsed_sec:.1f} seconds ({elapsed_sec/60:.1f} minutes).")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}% (Achieved at Epoch {best_epoch})")
    print(f"Best Model Checkpoint:   {best_model_path}")

    # Save history to CSV
    with open(history_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])
        for i in range(len(history["epoch"])):
            writer.writerow([
                history["epoch"][i],
                f"{history['train_loss'][i]:.6f}",
                f"{history['train_acc'][i]:.4f}",
                f"{history['val_loss'][i]:.6f}",
                f"{history['val_acc'][i]:.4f}",
                f"{history['lr'][i]:.8f}",
            ])
    print(f"Training history saved:   {history_csv_path}")

    # Generate training curves plot
    plot_curves(history, curves_png_path)
    print(f"Learning curves plotted: {curves_png_path}")

    # Evaluate best checkpoint on held-out test set
    print("\n" + "=" * 65)
    print("       Evaluating Best Model on Held-Out Test Set (95 Videos)")
    print("=" * 65)
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = evaluate_epoch(model, test_loader, criterion, device)
    print(f"Final Test Loss:     {test_loss:.4f}")
    print(f"Final Test Accuracy: {test_acc:.2f}% ({round(test_acc * len(test_loader.dataset) / 100)} / {len(test_loader.dataset)} correctly classified)")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="SignBridgeAI/configs/pilot25.yaml",
        help="Path to experiment config YAML",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        if (Path.cwd() / config_path).exists():
            config_path = (Path.cwd() / config_path).resolve()
        else:
            config_path = (_project_root / config_path).resolve()

    train_pipeline(config_path)


if __name__ == "__main__":
    main()
