"""SignBridge AI — Train Continuous ISL-to-English Translation Model (5,000 Samples).

Trains the continuous sequence-to-sequence model on 4,029 training samples using:
- SentencePiece BPE tokenizer (2,000 subwords)
- 300-D face-free features (8 pose + 42 hands: 150 spatial + 150 velocity)
- Conv1D + BiGRU encoder, Bahdanau cross-attention, GRU decoder
- Mixed precision (torch.amp) on CUDA
- Validation checkpointing and early stopping
- Held-out evaluation across BLEU-1..4, ROUGE-L, chrF on 513 test samples
"""

import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

import json
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig
from SignBridgeAI.src.continuous_translation.dataset import (
    ContinuousSignDataset,
    SentencePieceTokenizer,
    collate_continuous_signs,
)
from SignBridgeAI.src.continuous_translation.evaluate import ContinuousTranslationEvaluator
from SignBridgeAI.src.continuous_translation.model import ContinuousSignToEnglishModel


def train_5k():
    config = ContinuousTranslationConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TRAINING 5,000-SAMPLE CONTINUOUS TRANSLATION MODEL ===")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    manifest_path = config.dataset_dir / "manifest_5k.csv"
    if not manifest_path.exists():
        manifest_path = config.dataset_dir / "manifest_subset.csv"

    df = pd.read_csv(manifest_path)
    print(f"Loaded manifest from {manifest_path}: {len(df)} total samples.")
    print(f"Splits: Train={len(df[df['split']=='train'])}, Dev={len(df[df['split']=='dev'])}, Test={len(df[df['split']=='test'])}")

    # 1. Load SentencePiece BPE Tokenizer
    spm_model_path = config.checkpoint_dir / "spm_bpe_5k.model"
    if not spm_model_path.exists():
        raise FileNotFoundError(f"SentencePiece model not found at {spm_model_path}. Run train_subword_tokenizer.py first.")

    tokenizer = SentencePieceTokenizer(spm_model_path)
    print(f"Loaded SentencePiece BPE tokenizer with {len(tokenizer)} subwords.")

    # 2. Datasets & Loaders
    batch_size = 32
    train_dataset = ContinuousSignDataset(df, tokenizer, config, split="train", cache_features=True)
    dev_dataset = ContinuousSignDataset(df, tokenizer, config, split="dev", cache_features=True)
    test_dataset = ContinuousSignDataset(df, tokenizer, config, split="test", cache_features=True)

    print(f"Dataset items ready: Train={len(train_dataset)}, Dev={len(dev_dataset)}, Test={len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_continuous_signs,
        drop_last=False,
        num_workers=0,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_continuous_signs,
        drop_last=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_continuous_signs,
        drop_last=False,
        num_workers=0,
    )

    # 3. Model, Loss, Optimizer
    vocab_size = len(tokenizer)
    model = ContinuousSignToEnglishModel(vocab_size=vocab_size, config=config)
    model.to(device)

    criterion = nn.CrossEntropyLoss(
        ignore_index=tokenizer.PAD_ID,
        label_smoothing=0.05,
    )

    lr = 1e-3
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4,
    )

    num_epochs = 20
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-5
    )

    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    patience = 6
    patience_counter = 0

    checkpoint_5k_path = config.checkpoint_dir / "continuous_translation_best_5k.pt"
    checkpoint_best_path = config.best_checkpoint_path

    history = []
    start_time = time.time()
    print(f"\nStarting training for {num_epochs} epochs with batch size {batch_size}...")

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_train_loss = 0.0
        train_steps = 0

        # Teacher forcing schedule: decay from 0.90 to 0.40
        tf_ratio = max(0.40, 0.90 - (epoch / num_epochs) * 0.50)

        for batch in train_loader:
            features = batch["features"].to(device)
            targets = batch["targets"].to(device)
            masks = batch["feature_mask"].to(device)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(
                    features,
                    targets,
                    feature_mask=masks,
                    teacher_forcing_ratio=tf_ratio,
                )
                shift_logits = logits[:, 1:, :].contiguous().view(-1, vocab_size)
                shift_targets = targets[:, 1:].contiguous().view(-1)
                loss = criterion(shift_logits, shift_targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            total_train_loss += loss.item()
            train_steps += 1

        avg_train_loss = total_train_loss / max(1, train_steps)

        # Validation loop
        model.eval()
        total_val_loss = 0.0
        val_steps = 0

        with torch.no_grad():
            for batch in dev_loader:
                features = batch["features"].to(device)
                targets = batch["targets"].to(device)
                masks = batch["feature_mask"].to(device)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(
                        features,
                        targets,
                        feature_mask=masks,
                        teacher_forcing_ratio=0.0,
                    )
                    shift_logits = logits[:, 1:, :].contiguous().view(-1, vocab_size)
                    shift_targets = targets[:, 1:].contiguous().view(-1)
                    v_loss = criterion(shift_logits, shift_targets)

                total_val_loss += v_loss.item()
                val_steps += 1

        avg_val_loss = total_val_loss / max(1, val_steps)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "learning_rate": round(current_lr, 6),
            "teacher_forcing": round(tf_ratio, 2)
        }
        history.append(epoch_record)

        is_best = avg_val_loss < best_val_loss
        status_flag = " [*BEST]" if is_best else ""
        print(f"Epoch [{epoch:02d}/{num_epochs:02d}] — Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.6f}{status_flag}")

        if is_best:
            best_val_loss = avg_val_loss
            patience_counter = 0
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": avg_val_loss,
                "vocab_size": vocab_size,
                "tokenizer_type": "sentencepiece",
                "spm_model_path": str(spm_model_path),
                "config": config,
            }
            torch.save(state, checkpoint_5k_path)
            torch.save(state, checkpoint_best_path)
            print(f"   -> Saved checkpoint to {checkpoint_5k_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch} (no validation improvement for {patience} epochs).")
                break

    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.1f}s. Best Val Loss: {best_val_loss:.4f}")

    # Save training history
    history_path = project_root / "logs" / "training_history_5k.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved training history to: {history_path}")

    # 4. Held-Out Evaluation on Test Split (513 samples)
    print("\n=== HELD-OUT TEST EVALUATION (513 Samples) ===")
    ckpt = torch.load(checkpoint_5k_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    evaluator = ContinuousTranslationEvaluator(config)
    test_metrics = evaluator.evaluate_model(
        model=model,
        test_dataset=test_dataset,
        tokenizer=tokenizer,
        device=str(device),
    )

    print("\n--- TEST BENCHMARK METRICS ---")
    for k, v in test_metrics.items():
        print(f"  {k:15s}: {v}")

    evaluator.save_evaluation_report(
        metrics=test_metrics,
        notes=f"Trained on 5,064 samples (4,029 train, 522 dev, 513 test) across 234 source videos with SentencePiece BPE. Best Val Loss: {best_val_loss:.4f}."
    )

    # 5. Generate 20+ Qualitative Predictions vs Reference
    print("\n=== GENERATING 20 QUALITATIVE COMPARISONS ===")
    qualitative_samples = []
    # Deterministic selection of 20 diverse test clips across different videos
    test_manifest = df[df["split"] == "test"].copy()
    unique_test_vids = test_manifest["video_ref"].drop_duplicates().tolist()

    selected_sample_indices = []
    for vid in unique_test_vids[:20]:
        matching = test_manifest[test_manifest["video_ref"] == vid].index.tolist()
        if matching:
            selected_sample_indices.append(matching[0])

    with torch.no_grad():
        for test_idx, global_idx in enumerate(selected_sample_indices):
            row = df.iloc[global_idx]
            sid = str(row["id"])
            gold = str(row["text"])
            vid = str(row["video_ref"])

            proc_path = config.processed_dir / f"{sid}.npy"
            if proc_path.exists():
                feats = np.load(proc_path)
            else:
                feats = np.zeros((10, 300), dtype=np.float32)

            feat_tensor = torch.tensor(feats, dtype=torch.float32, device=device)
            pred_ids = model.translate(
                feat_tensor,
                max_length=40,
                sos_id=tokenizer.SOS_ID,
                eos_id=tokenizer.EOS_ID,
                repetition_penalty=1.6,
                block_consecutive_repeats=True,
            )
            pred_text = tokenizer.decode(pred_ids, remove_special_tokens=True)

            qualitative_samples.append({
                "index": test_idx + 1,
                "sample_id": sid,
                "video_ref": vid,
                "reference": gold,
                "prediction": pred_text
            })

    qual_path = project_root / "logs" / "qualitative_predictions_5k.json"
    qual_path.write_text(json.dumps(qualitative_samples, indent=2), encoding="utf-8")
    print(f"Saved 20 qualitative comparisons to: {qual_path}")

    return test_metrics, qualitative_samples


if __name__ == "__main__":
    train_5k()
