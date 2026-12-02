"""SignBridge AI — Phase 12.10 Isolated ISL Visual Lexical Backbone Pretraining.

Trains IsolatedV2BackboneClassifier strictly on 300-D V2 hybrid features under
official isolated train/val/test partitions with label smoothing, masked temporal
mean pooling, and training-only length-preserving kinematic augmentation.

Evaluates overall metrics (acc, macro F1, top-1/top-5, confusion matrix, per-class P/R)
AND dedicated performance on the exact gloss classes shared with Stage A.
Saves checkpoint exclusively to checkpoints/experimental/conversational_stage_a_p12_10/.
"""

from collections import Counter
import json
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.conversational.p12_10_pretraining import IsolatedV2BackboneClassifier

MANIFEST_PATH = PROJECT_ROOT / "datasets" / "metadata" / "p12_10_isolated_manifest.csv"
CKPT_DIR = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_10"
LOGS_DIR = PROJECT_ROOT / "logs"

PROTECTED_CHECKPOINTS = {
    "checkpoints/best.pt": "a34dd82261ff0b1076ae03118a13a951f4de647679326113e5ec69d5193ae721",
    "checkpoints/phase2_alphabet/best_alphabet_mlp.pt": "77bd5f0435238b1b7e371645ed3f8462b1c11989ad814a07bb60a2ee82df1860",
    "checkpoints/experimental/conversational_stage_a/stage_a_best.pt": "cd6962e8131142f8be35f725e96421f3b9a8debe34c67457f2d1ff09b12f3886",
    "checkpoints/experimental/conversational_stage_a_p12_8/stage_a_best.pt": "f9a2900a2f2fc0d5240cecc214c22e7ec2b2c12feac55df3c4c3ae45fbb88e80",
}


def augment_v2_sequence(feats_300: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply label-preserving temporal + spatial jitter and recompute velocity consistently."""
    T = feats_300.shape[0]
    sp = feats_300[:, :150].astype(np.float32)

    # 1. Mild temporal speed resampling (0.85x..1.15x)
    speed = float(rng.uniform(0.85, 1.15))
    new_T = max(6, int(round(T * speed)))
    if new_T != T:
        src_t = np.linspace(0.0, float(T - 1), T, dtype=np.float32)
        dst_t = np.linspace(0.0, float(T - 1), new_T, dtype=np.float32)
        sp_new = np.empty((new_T, 150), dtype=np.float32)
        for d in range(150):
            sp_new[:, d] = np.interp(dst_t, src_t, sp[:, d])
        sp = sp_new

    # 2. Mild uniform scale + additive Gaussian noise on valid non-zero landmarks
    scale_aug = float(rng.uniform(0.93, 1.07))
    nonzero_mask = np.abs(sp) > 1e-6
    noise = rng.normal(0.0, 0.012, size=sp.shape).astype(np.float32)
    sp = np.where(nonzero_mask, sp * scale_aug + noise, 0.0).astype(np.float32)

    # 3. Recompute temporal velocity strictly AFTER spatial perturbation
    vel = np.zeros_like(sp)
    if sp.shape[0] > 1:
        vel[1:] = sp[1:] - sp[:-1]
    return np.concatenate([sp, vel], axis=-1).astype(np.float32)


class IsolatedISLDataset(Dataset):
    def __init__(self, manifest_df: pd.DataFrame, split: str, augment: bool = False, seed: int = 42):
        self.df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        self.records = self.df.to_dict("records")
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        r = self.records[idx]
        arr = np.load(PROJECT_ROOT / "datasets" / r["feature_path_v2"]).astype(np.float32)
        if self.augment:
            arr = augment_v2_sequence(arr, self.rng)
        return {
            "sample_id": r["sample_id"],
            "class_id": int(r["isolated_class_id"]),
            "class_name": r["isolated_class_name"],
            "canonical_gloss": str(r["canonical_stage_a_gloss"]) if pd.notna(r["canonical_stage_a_gloss"]) else "",
            "is_shared": bool(r["is_shared_with_stage_a"]),
            "features": torch.tensor(arr, dtype=torch.float32),
            "length": int(arr.shape[0]),
        }


def collate_isolated(batch: List[Dict]) -> Dict:
    B = len(batch)
    lens = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    max_T = int(lens.max().item())
    feats = torch.zeros((B, max_T, 300), dtype=torch.float32)
    mask = torch.zeros((B, max_T), dtype=torch.bool)
    for i, b in enumerate(batch):
        f = b["features"]
        feats[i, : f.shape[0], :] = f
        mask[i, : f.shape[0]] = True
    labels = torch.tensor([b["class_id"] for b in batch], dtype=torch.long)
    return {
        "features": feats,
        "feature_lengths": lens,
        "feature_mask": mask,
        "labels": labels,
        "sample_ids": [b["sample_id"] for b in batch],
        "class_names": [b["class_name"] for b in batch],
        "canonical_glosses": [b["canonical_gloss"] for b in batch],
        "is_shared": [b["is_shared"] for b in batch],
    }


def compute_classification_metrics(
    y_true: List[int],
    probs: np.ndarray,
    id_to_meta: Dict[int, Dict],
) -> Dict:
    n = len(y_true)
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred = probs.argmax(axis=1)
    top1_acc = float((y_pred == y_true_arr).mean() * 100.0) if n else 0.0

    # Top-5 accuracy
    k = min(5, probs.shape[1])
    top5_idx = np.argsort(-probs, axis=1)[:, :k]
    top5_hits = sum(int(y_true_arr[i] in top5_idx[i]) for i in range(n))
    top5_acc = float(top5_hits / max(n, 1) * 100.0)

    # Per-class precision, recall, F1 over classes present in y_true or y_pred
    present_classes = sorted(set(y_true_arr.tolist()))
    num_all_classes = probs.shape[1]
    conf_mat = np.zeros((num_all_classes, num_all_classes), dtype=np.int64)
    for t, p in zip(y_true_arr, y_pred):
        conf_mat[t, p] += 1

    per_class = []
    f1s_present = []
    f1s_shared_present = []
    shared_correct = 0
    shared_total = 0

    for cid in range(num_all_classes):
        tp = int(conf_mat[cid, cid])
        support = int(conf_mat[cid, :].sum())
        pred_cnt = int(conf_mat[:, cid].sum())
        prec = tp / pred_cnt if pred_cnt > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        meta = id_to_meta[cid]
        if support > 0:
            f1s_present.append(f1)
            if meta["is_shared"]:
                f1s_shared_present.append(f1)
                shared_correct += tp
                shared_total += support
        per_class.append({
            "class_id": cid,
            "class_name": meta["class_name"],
            "canonical_stage_a_gloss": meta["canonical_gloss"],
            "is_shared_with_stage_a": meta["is_shared"],
            "support": support,
            "predicted_count": pred_cnt,
            "tp": tp,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        })

    # Shared-class subset top-5
    shared_indices = [i for i, y in enumerate(y_true_arr) if id_to_meta[int(y)]["is_shared"]]
    shared_top5 = (
        sum(int(y_true_arr[i] in top5_idx[i]) for i in shared_indices) / max(len(shared_indices), 1) * 100.0
    )

    return {
        "sample_count": n,
        "present_classes": len(present_classes),
        "top1_accuracy_pct": round(top1_acc, 2),
        "top5_accuracy_pct": round(top5_acc, 2),
        "macro_f1_present_pct": round(float(np.mean(f1s_present) * 100.0) if f1s_present else 0.0, 2),
        "shared_stage_a_subset": {
            "sample_count": shared_total,
            "classes_present": len(f1s_shared_present),
            "top1_accuracy_pct": round(shared_correct / max(shared_total, 1) * 100.0, 2),
            "top5_accuracy_pct": round(shared_top5, 2),
            "macro_f1_pct": round(float(np.mean(f1s_shared_present) * 100.0) if f1s_shared_present else 0.0, 2),
        },
        "per_class": per_class,
        "confusion_matrix": conf_mat.tolist(),
    }


@torch.no_grad()
def evaluate_split(model, loader, device, id_to_meta, criterion) -> Tuple[float, Dict]:
    model.eval()
    loss_sum = 0.0
    items = 0
    all_y = []
    all_probs = []
    for batch in loader:
        feats = batch["features"].to(device)
        lens = batch["feature_lengths"].to(device)
        mask = batch["feature_mask"].to(device)
        labels = batch["labels"].to(device)

        logits, _ = model(feats, lens, mask)
        loss = criterion(logits, labels)
        loss_sum += float(loss.item()) * feats.size(0)
        items += feats.size(0)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_y.extend(labels.cpu().tolist())

    probs_cat = np.concatenate(all_probs, axis=0)
    metrics = compute_classification_metrics(all_y, probs_cat, id_to_meta)
    return loss_sum / max(items, 1), metrics


def main():
    import hashlib
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(MANIFEST_PATH)
    num_classes = int(df["isolated_class_id"].max()) + 1

    id_to_meta = {}
    for cid, grp in df.groupby("isolated_class_id"):
        r0 = grp.iloc[0]
        id_to_meta[int(cid)] = {
            "class_name": str(r0["isolated_class_name"]),
            "canonical_gloss": str(r0["canonical_stage_a_gloss"]) if pd.notna(r0["canonical_stage_a_gloss"]) else "",
            "is_shared": bool(r0["is_shared_with_stage_a"]),
        }

    ds_train = IsolatedISLDataset(df, "train", augment=True, seed=seed)
    ds_train_eval = IsolatedISLDataset(df, "train", augment=False, seed=seed)
    ds_val = IsolatedISLDataset(df, "val", augment=False, seed=seed)
    ds_test = IsolatedISLDataset(df, "test", augment=False, seed=seed)

    batch_size = 16
    g = torch.Generator().manual_seed(seed)
    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, generator=g, collate_fn=collate_isolated)
    loader_train_eval = DataLoader(ds_train_eval, batch_size=batch_size, shuffle=False, collate_fn=collate_isolated)
    loader_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, collate_fn=collate_isolated)
    loader_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, collate_fn=collate_isolated)

    model = IsolatedV2BackboneClassifier(
        num_classes=num_classes,
        input_dim=300,
        d_model=128,
        conv_kernel_size=5,
        conv_stride=2,
        conv_padding=2,
        conv_dilation=1,
        gru_hidden_size=128,
        gru_num_layers=2,
        dropout=0.2,
    ).to(device)

    # Inverse-sqrt smoothed class weights to prevent tail classes (n=4-8) underfitting
    train_counts = Counter(ds_train.df["isolated_class_id"].tolist())
    weights = torch.tensor(
        [1.0 / max(train_counts.get(i, 1), 1) ** 0.5 for i in range(num_classes)],
        dtype=torch.float32,
        device=device,
    )
    weights = weights / weights.mean()
    criterion_train = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    criterion_eval = nn.CrossEntropyLoss()

    max_epochs = 80
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Training IsolatedV2BackboneClassifier on {device} | classes={num_classes} | train={len(ds_train)} val={len(ds_val)} test={len(ds_test)}")
    t0 = time.time()
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_items = 0
        for batch in loader_train:
            feats = batch["features"].to(device)
            lens = batch["feature_lengths"].to(device)
            mask = batch["feature_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits, _ = model(feats, lens, mask)
            loss = criterion_train(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * feats.size(0)
            tr_items += feats.size(0)
        scheduler.step()

        tr_loss_avg = tr_loss_sum / max(tr_items, 1)
        val_loss, val_m = evaluate_split(model, loader_val, device, id_to_meta, criterion_eval)
        val_acc = val_m["top1_accuracy_pct"]
        val_shared_acc = val_m["shared_stage_a_subset"]["top1_accuracy_pct"]

        improved = (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss)
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "id_to_meta": id_to_meta,
                "val_metrics": {k: v for k, v in val_m.items() if k != "confusion_matrix"},
                "config": {
                    "num_classes": num_classes,
                    "input_dim": 300,
                    "d_model": 128,
                    "conv_kernel_size": 5,
                    "conv_stride": 2,
                    "conv_padding": 2,
                    "gru_hidden_size": 128,
                    "gru_num_layers": 2,
                    "dropout": 0.2,
                },
            }, CKPT_DIR / "isolated_pretrained_best.pt")

        history.append({
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "train_loss": round(tr_loss_avg, 4),
            "val_loss": round(val_loss, 4),
            "val_top1_acc": val_acc,
            "val_top5_acc": val_m["top5_accuracy_pct"],
            "val_macro_f1": val_m["macro_f1_present_pct"],
            "val_shared_top1_acc": val_shared_acc,
        })
        if epoch % 10 == 0 or improved:
            mark = "*" if improved else " "
            print(
                f"Epoch {epoch:02d}/{max_epochs} | TrLoss={tr_loss_avg:.4f} | ValLoss={val_loss:.4f} "
                f"Acc={val_acc:5.2f}% Top5={val_m['top5_accuracy_pct']:5.2f}% F1={val_m['macro_f1_present_pct']:5.2f}% "
                f"SharedAcc={val_shared_acc:5.2f}% {mark}",
                flush=True,
            )

    train_time_s = time.time() - t0
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    pd.DataFrame(history).to_csv(LOGS_DIR / "p12_10_isolated_training_history.csv", index=False)

    # Load best checkpoint and evaluate Train, Val, Test cleanly
    best_ckpt = torch.load(CKPT_DIR / "isolated_pretrained_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    tr_loss_clean, tr_m = evaluate_split(model, loader_train_eval, device, id_to_meta, criterion_eval)
    va_loss_clean, va_m = evaluate_split(model, loader_val, device, id_to_meta, criterion_eval)
    te_loss_clean, te_m = evaluate_split(model, loader_test, device, id_to_meta, criterion_eval)

    # Save full report (including confusion matrix & per-class metrics separately cleanly)
    report = {
        "best_epoch": best_epoch,
        "training_time_sec": round(train_time_s, 2),
        "peak_gpu_vram_mb": peak_vram_mb,
        "checkpoint": str((CKPT_DIR / "isolated_pretrained_best.pt").relative_to(PROJECT_ROOT)),
        "signer_limitation_note": (
            "INCLUDE videos do not annotate signer_id (manifest marks all student_signer). "
            "Official train/val/test partitions are video-disjoint across the same 7 signers, "
            "NOT unseen-signer generalization."
        ),
        "train": {k: v for k, v in tr_m.items() if k not in ("confusion_matrix", "per_class")},
        "val": {k: v for k, v in va_m.items() if k not in ("confusion_matrix", "per_class")},
        "test": {k: v for k, v in te_m.items() if k not in ("confusion_matrix", "per_class")},
        "train_loss": round(tr_loss_clean, 4),
        "val_loss": round(va_loss_clean, 4),
        "test_loss": round(te_loss_clean, 4),
        "test_per_class": te_m["per_class"],
        "val_per_class": va_m["per_class"],
        "test_confusion_matrix": te_m["confusion_matrix"],
    }
    (LOGS_DIR / "p12_10_isolated_pretraining_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== ISOLATED PRETRAINING BEST CHECKPOINT RESULTS ===")
    for name, loss_v, m in [("train", tr_loss_clean, tr_m), ("val", va_loss_clean, va_m), ("test", te_loss_clean, te_m)]:
        sh = m["shared_stage_a_subset"]
        print(
            f"  {name:5s}: N={m['sample_count']:3d} | Loss={loss_v:.4f} | Top1={m['top1_accuracy_pct']:5.2f}% | "
            f"Top5={m['top5_accuracy_pct']:5.2f}% | MacroF1={m['macro_f1_present_pct']:5.2f}% | "
            f"Shared54(N={sh['sample_count']}): Top1={sh['top1_accuracy_pct']:5.2f}% Top5={sh['top5_accuracy_pct']:5.2f}% F1={sh['macro_f1_pct']:5.2f}%"
        )
    print(f"  Training time: {train_time_s:.1f}s | Peak GPU VRAM: {peak_vram_mb:.1f} MB")


if __name__ == "__main__":
    main()
