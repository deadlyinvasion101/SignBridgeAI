"""SignBridge AI — SignCLIP Training Engine.

Trains the lightweight Spatial-Temporal Transformer visual encoder against frozen
all-MiniLM-L6-v2 text embeddings using symmetric InfoNCE contrastive learning
with source-video-aware batch construction, mixed precision, and validation checkpointing.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

from SignBridgeAI.src.sign_clip.config import SignCLIPConfig
from SignBridgeAI.src.sign_clip.dataset import (
    GroupAwareBatchSampler,
    SignCLIPDataset,
    SourceVideoAwareBatchSampler,
    collate_sign_clip,
)
from SignBridgeAI.src.sign_clip.model import SignCLIPModel


def convert_floats(obj):
    if isinstance(obj, dict):
        return {k: convert_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_floats(v) for v in obj]
    elif isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def evaluate_retrieval(
    model: SignCLIPModel,
    dataloader: DataLoader,
    device: torch.device,
    split_name: str = "val",
) -> Dict[str, float]:
    """Compute exact Video-to-Text and Text-to-Video retrieval metrics."""
    model.eval()
    all_v_embs = []
    all_t_embs = []
    all_texts = []
    all_ids = []

    with torch.no_grad():
        for batch in dataloader:
            feats = batch["features"].to(device)
            mask = batch["feature_mask"].to(device)
            t_embs = batch["text_embeddings"].to(device)

            v_embs = model.encode_video(feats, mask=mask)
            all_v_embs.append(v_embs.cpu())
            all_t_embs.append(t_embs.cpu())
            all_texts.extend(batch["texts"])
            all_ids.extend(batch["ids"])

    V = torch.cat(all_v_embs, dim=0)  # [N, 384]
    T = torch.cat(all_t_embs, dim=0)  # [N, 384]
    N = V.size(0)

    # Full cosine similarity matrix [N, N]
    sim_matrix = torch.mm(V, T.t())  # [N, N]

    # Contrastive validation loss
    with torch.no_grad():
        scale = model.logit_scale.exp().clamp(max=model.config.max_temperature).cpu()
        scaled_sim = scale * sim_matrix
        loss_v2t = F.cross_entropy(scaled_sim, torch.arange(N)).item()
        loss_t2v = F.cross_entropy(scaled_sim.t(), torch.arange(N)).item()
        eval_loss = 0.5 * (loss_v2t + loss_t2v)

    # 1. Video-to-Text Retrieval
    # For each video i, rank all texts j=0..N-1
    v2t_ranks = []
    for i in range(N):
        scores = sim_matrix[i].numpy()
        # Find position of true index i
        rank = int(np.where(np.argsort(-scores) == i)[0][0]) + 1  # 1-indexed rank
        v2t_ranks.append(rank)

    v2t_ranks = np.array(v2t_ranks)
    v2t_r1 = float(np.mean(v2t_ranks <= 1) * 100.0)
    v2t_r5 = float(np.mean(v2t_ranks <= 5) * 100.0)
    v2t_r10 = float(np.mean(v2t_ranks <= 10) * 100.0)
    v2t_mrr = float(np.mean(1.0 / v2t_ranks))
    v2t_median_rank = float(np.median(v2t_ranks))

    # 2. Text-to-Video Retrieval
    # For each text j, rank all videos i=0..N-1
    t2v_ranks = []
    for j in range(N):
        scores = sim_matrix[:, j].numpy()
        rank = int(np.where(np.argsort(-scores) == j)[0][0]) + 1
        t2v_ranks.append(rank)

    t2v_ranks = np.array(t2v_ranks)
    t2v_r1 = float(np.mean(t2v_ranks <= 1) * 100.0)
    t2v_r5 = float(np.mean(t2v_ranks <= 5) * 100.0)
    t2v_r10 = float(np.mean(t2v_ranks <= 10) * 100.0)
    t2v_mrr = float(np.mean(1.0 / t2v_ranks))
    t2v_median_rank = float(np.median(t2v_ranks))

    # Pairwise Cosine Similarities
    pos_sims = torch.diagonal(sim_matrix).numpy()
    mask_off = ~np.eye(N, dtype=bool)
    neg_sims = sim_matrix.numpy()[mask_off]

    return {
        f"{split_name}_loss": eval_loss,
        f"{split_name}_v2t_r1": v2t_r1,
        f"{split_name}_v2t_r5": v2t_r5,
        f"{split_name}_v2t_r10": v2t_r10,
        f"{split_name}_v2t_mrr": v2t_mrr,
        f"{split_name}_v2t_median_rank": v2t_median_rank,
        f"{split_name}_t2v_r1": t2v_r1,
        f"{split_name}_t2v_r5": t2v_r5,
        f"{split_name}_t2v_r10": t2v_r10,
        f"{split_name}_t2v_mrr": t2v_mrr,
        f"{split_name}_t2v_median_rank": t2v_median_rank,
        f"{split_name}_mean_pos_sim": float(np.mean(pos_sims)),
        f"{split_name}_mean_neg_sim": float(np.mean(neg_sims)),
        f"{split_name}_temperature": float(1.0 / scale.item()),
    }


def run_training(
    is_diagnostic: bool = False,
    pooling_type: str = "temporal_attention",
    loss_type: str = "group_aware",
):
    config = SignCLIPConfig()
    config.pooling_type = pooling_type
    config.loss_type = loss_type
    device = torch.device(config.device)
    print(f"=== SIGNBRIDGE AI — SIGNCLIP TRAINING ENGINE ===")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Pooling Type: {pooling_type}")
    print(f"Loss Type: {loss_type}")
    print(f"Diagnostic Mode: {is_diagnostic}")

    # 1. Datasets
    print("\n[1/4] Loading SignCLIP datasets with precomputed 384-D text embeddings...")
    train_dataset = SignCLIPDataset(config, split="train", cache_features=True)
    dev_dataset = SignCLIPDataset(config, split="dev", cache_features=True)
    test_dataset = SignCLIPDataset(config, split="test", cache_features=True)
    print(f"Samples loaded: Train={len(train_dataset)}, Dev={len(dev_dataset)}, Test={len(test_dataset)}")

    # In diagnostic mode, slice to 48 train and 24 dev samples
    if is_diagnostic:
        train_dataset.samples = train_dataset.samples[:48]
        dev_dataset.samples = dev_dataset.samples[:24]
        num_epochs = 5
        batch_size = 16
        print(f"Diagnostic slice active: Train={len(train_dataset)}, Dev={len(dev_dataset)}, Epochs={num_epochs}")
    else:
        num_epochs = config.num_epochs
        batch_size = config.batch_size

    # Batch sampler selection
    if loss_type == "group_aware":
        train_sampler = GroupAwareBatchSampler(
            train_dataset,
            batch_size=batch_size,
            clips_per_video=config.clips_per_video,
            shuffle=True,
        )
    else:
        train_sampler = SourceVideoAwareBatchSampler(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_sign_clip,
        num_workers=0,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_sign_clip,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_sign_clip,
        num_workers=0,
    )

    # 2. Model & Optimizer
    print("\n[2/4] Initializing SignCLIP Model...")
    model = SignCLIPModel(config)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"SignCLIP Visual Transformer Parameters: {total_params:,} (Trainable: {total_params:,})")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.use_amp and device.type == "cuda")

    # Cosine annealing learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    # 3. Training Loop
    print(f"\n[3/4] Training for {num_epochs} epochs with batch size {batch_size}...")
    history = []
    best_mrr = -1.0
    ckpt_suffix = "group_aware" if loss_type == "group_aware" else ("temporal_attn" if pooling_type == "temporal_attention" else "mean")
    best_checkpoint_path = config.checkpoint_dir / (f"sign_clip_{ckpt_suffix}_diagnostic.pt" if is_diagnostic else f"sign_clip_{ckpt_suffix}_best.pt")

    start_time = time.time()
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_losses = []
        train_v2t_accs = []
        train_pos_sims = []

        epoch_start = time.time()
        for batch in train_loader:
            feats = batch["features"].to(device)
            mask = batch["feature_mask"].to(device)
            t_embs = batch["text_embeddings"].to(device)
            texts = batch["texts"]
            vrefs = batch["video_refs"]

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=config.use_amp and device.type == "cuda"):
                loss, metrics = model(feats, t_embs, mask=mask, texts=texts, video_refs=vrefs)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(metrics["loss"])
            train_v2t_accs.append(metrics["v2t_top1"])
            train_pos_sims.append(metrics["pos_sim"])

        scheduler.step()
        epoch_dur = time.time() - epoch_start

        mean_train_loss = float(np.mean(train_losses))
        mean_v2t_acc = float(np.mean(train_v2t_accs))
        mean_pos_sim = float(np.mean(train_pos_sims))

        # Evaluate on validation split
        val_metrics = evaluate_retrieval(model, dev_loader, device, split_name="dev")
        current_mrr = val_metrics["dev_v2t_mrr"]

        # Track history
        epoch_entry = {
            "epoch": epoch,
            "train_loss": mean_train_loss,
            "train_v2t_top1": mean_v2t_acc,
            "train_pos_sim": mean_pos_sim,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_duration_sec": epoch_dur,
            **val_metrics,
        }
        history.append(epoch_entry)

        print(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] "
            f"Loss: {mean_train_loss:.4f} (Dev: {val_metrics['dev_loss']:.4f}) | "
            f"V2T R@1: {val_metrics['dev_v2t_r1']:.1f}% | "
            f"R@5: {val_metrics['dev_v2t_r5']:.1f}% | "
            f"MRR: {val_metrics['dev_v2t_mrr']:.4f} | "
            f"PosSim: {val_metrics['dev_mean_pos_sim']:.3f} | "
            f"NegSim: {val_metrics['dev_mean_neg_sim']:.3f} | "
            f"Time: {epoch_dur:.1f}s"
        )

        # Checkpoint on best MRR
        if current_mrr > best_mrr:
            best_mrr = current_mrr
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "val_metrics": val_metrics,
                    "history": history,
                },
                best_checkpoint_path,
            )
            print(f"  --> Saved new best checkpoint (MRR: {best_mrr:.4f}) to {best_checkpoint_path}")

    total_train_time = time.time() - start_time
    print(f"\nTraining completed in {total_train_time:.1f}s. Best Dev MRR: {best_mrr:.4f}")

    # 4. Final Evaluation on Held-Out Test Split
    print("\n[4/4] Evaluating Best Checkpoint on Unseen Test Split (513 Samples)...")
    best_ckpt = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device)

    test_metrics = evaluate_retrieval(model, test_loader, device, split_name="test")
    print(f"--- TEST SET RETRIEVAL BENCHMARKS ---")
    print(f"Test Contrastive Loss   : {test_metrics['test_loss']:.4f}")
    print(f"Video-to-Text Recall@1  : {test_metrics['test_v2t_r1']:.2f}%")
    print(f"Video-to-Text Recall@5  : {test_metrics['test_v2t_r5']:.2f}%")
    print(f"Video-to-Text Recall@10 : {test_metrics['test_v2t_r10']:.2f}%")
    print(f"Video-to-Text MRR       : {test_metrics['test_v2t_mrr']:.4f}")
    print(f"Video-to-Text Median    : {test_metrics['test_v2t_median_rank']:.1f}")
    print(f"Text-to-Video Recall@1  : {test_metrics['test_t2v_r1']:.2f}%")
    print(f"Text-to-Video Recall@5  : {test_metrics['test_t2v_r5']:.2f}%")
    print(f"Text-to-Video Recall@10 : {test_metrics['test_t2v_r10']:.2f}%")
    print(f"Text-to-Video MRR       : {test_metrics['test_t2v_mrr']:.4f}")
    print(f"Text-to-Video Median    : {test_metrics['test_t2v_median_rank']:.1f}")
    print(f"Matched Pos Cosine Sim  : {test_metrics['test_mean_pos_sim']:.4f}")
    print(f"Mismatched Neg Cosine   : {test_metrics['test_mean_neg_sim']:.4f}")

    # Save summary log
    log_name = f"sign_clip_{ckpt_suffix}_diagnostic_summary.json" if is_diagnostic else f"sign_clip_{ckpt_suffix}_training_summary.json"
    summary_path = project_root / "logs" / log_name
    summary_data = {
        "is_diagnostic": is_diagnostic,
        "pooling_type": pooling_type,
        "total_train_time_sec": total_train_time,
        "epochs": num_epochs,
        "batch_size": batch_size,
        "parameters": total_params,
        "best_dev_mrr": best_mrr,
        "test_metrics": test_metrics,
        "history": history,
    }
    summary_path.write_text(json.dumps(convert_floats(summary_data), indent=2), encoding="utf-8")
    print(f"Saved training summary log to: {summary_path}")
    return summary_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignCLIP Training Engine")
    parser.add_argument("--diagnostic", action="store_true", help="Run 5-epoch diagnostic on small slice")
    parser.add_argument("--pooling", type=str, default="temporal_attention", choices=["mean", "temporal_attention"], help="Temporal pooling architecture")
    parser.add_argument("--loss", type=str, default="group_aware", choices=["hard_infonce", "group_aware"], help="Contrastive loss objective")
    args = parser.parse_args()
    run_training(is_diagnostic=args.diagnostic, pooling_type=args.pooling, loss_type=args.loss)
