"""SignBridge AI — Continuous Translation Training Engine.

Trains the continuous ISL sequence-to-English translation model on the iSign / ISLTranslate
subset with mixed precision, gradient clipping, and validation checkpointing.
"""

import os
from pathlib import Path
import time
from typing import Dict, Optional, Tuple
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig
from SignBridgeAI.src.continuous_translation.dataset import (
    ContinuousSignDataset,
    WordTokenizer,
    collate_continuous_signs,
)
from SignBridgeAI.src.continuous_translation.evaluate import ContinuousTranslationEvaluator
from SignBridgeAI.src.continuous_translation.model import ContinuousSignToEnglishModel


class ContinuousTranslationTrainer:
    """Trainer optimized for RTX 4050 6GB GPU and 16GB RAM."""

    def __init__(self, config: Optional[ContinuousTranslationConfig] = None):
        self.config = config or ContinuousTranslationConfig()
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(self.config.device)
        print(f"[Trainer] Initialized on device: {self.device}")

    def train(
        self,
        manifest_df: pd.DataFrame,
        num_epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
    ) -> Tuple[ContinuousSignToEnglishModel, WordTokenizer, Dict[str, float]]:
        """Execute end-to-end training and return best model, tokenizer, and evaluation metrics."""
        epochs = num_epochs or self.config.num_epochs
        bs = batch_size or self.config.batch_size
        lr = learning_rate or self.config.learning_rate

        # 1. Build English Word Tokenizer from training texts
        train_texts = manifest_df[manifest_df["split"] == "train"]["text"].dropna().tolist()
        tokenizer = WordTokenizer(max_vocab_size=3000, min_freq=1)
        tokenizer.build_vocab(train_texts)
        vocab_path = self.config.checkpoint_dir / "continuous_translation_vocab.json"
        tokenizer.save(vocab_path)
        print(f"[Trainer] Vocabulary constructed: {len(tokenizer)} tokens. Saved to {vocab_path}")

        # 2. Datasets & Loaders
        train_dataset = ContinuousSignDataset(manifest_df, tokenizer, self.config, split="train")
        dev_dataset = ContinuousSignDataset(manifest_df, tokenizer, self.config, split="dev")
        test_dataset = ContinuousSignDataset(manifest_df, tokenizer, self.config, split="test")

        print(
            f"[Trainer] Splits loaded: Train={len(train_dataset)}, Dev={len(dev_dataset)}, Test={len(test_dataset)}"
        )

        if len(train_dataset) == 0:
            raise ValueError("Training dataset contains 0 samples! Ensure poses are downloaded.")

        train_loader = DataLoader(
            train_dataset,
            batch_size=bs,
            shuffle=True,
            collate_fn=collate_continuous_signs,
            drop_last=False,
        )

        dev_loader = (
            DataLoader(
                dev_dataset,
                batch_size=bs,
                shuffle=False,
                collate_fn=collate_continuous_signs,
                drop_last=False,
            )
            if len(dev_dataset) > 0
            else None
        )

        # 3. Model, Loss, Optimizer
        model = ContinuousSignToEnglishModel(vocab_size=len(tokenizer), config=self.config)
        model.to(self.device)

        criterion = nn.CrossEntropyLoss(
            ignore_index=WordTokenizer.PAD_ID,
            label_smoothing=0.02,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=self.config.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )

        scaler = torch.amp.GradScaler("cuda", enabled=(self.config.use_amp and self.device.type == "cuda"))

        best_val_loss = float("inf")
        best_checkpoint = self.config.best_checkpoint_path

        # 4. Training Loop
        print(f"\n[Trainer] Starting training for {epochs} epochs...")
        start_time = time.time()

        for epoch in range(1, epochs + 1):
            model.train()
            total_train_loss = 0.0
            train_steps = 0

            # Teacher forcing decay from 0.95 down to 0.45
            tf_ratio = max(0.45, 0.95 - (epoch / max(1, epochs)) * 0.50)

            for batch in train_loader:
                features = batch["features"].to(self.device)
                targets = batch["targets"].to(self.device)
                masks = batch["feature_mask"].to(self.device)

                optimizer.zero_grad()

                with torch.amp.autocast("cuda", enabled=(self.config.use_amp and self.device.type == "cuda")):
                    logits = model(
                        features,
                        targets,
                        feature_mask=masks,
                        teacher_forcing_ratio=tf_ratio,
                    )
                    # Reshape for cross entropy: [B * (L-1), Vocab] vs [B * (L-1)]
                    shift_logits = logits[:, 1:, :].contiguous().view(-1, len(tokenizer))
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

            # Validation
            val_loss = avg_train_loss
            if dev_loader is not None and len(dev_loader) > 0:
                model.eval()
                total_val_loss = 0.0
                val_steps = 0
                with torch.no_grad():
                    for batch in dev_loader:
                        features = batch["features"].to(self.device)
                        targets = batch["targets"].to(self.device)
                        masks = batch["feature_mask"].to(self.device)

                        with torch.amp.autocast("cuda", enabled=(self.config.use_amp and self.device.type == "cuda")):
                            logits = model(
                                features,
                                targets,
                                feature_mask=masks,
                                teacher_forcing_ratio=0.0,
                            )
                            shift_logits = logits[:, 1:, :].contiguous().view(-1, len(tokenizer))
                            shift_targets = targets[:, 1:].contiguous().view(-1)
                            v_loss = criterion(shift_logits, shift_targets)

                        total_val_loss += v_loss.item()
                        val_steps += 1
                val_loss = total_val_loss / max(1, val_steps)

            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] — Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | TF: {tf_ratio:.2f}"
            )
            scheduler.step()

            # Checkpoint best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": val_loss,
                        "vocab_size": len(tokenizer),
                        "config": self.config,
                    },
                    best_checkpoint,
                )
                print(f"  --> Saved new best checkpoint to {best_checkpoint} (Val Loss: {val_loss:.4f})")

        elapsed_sec = time.time() - start_time
        print(f"\n[Trainer] Training complete in {elapsed_sec:.1f}s. Best Val Loss: {best_val_loss:.4f}")

        # 5. Load best model and evaluate on held-out test split
        checkpoint = torch.load(best_checkpoint, map_location=self.device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        evaluator = ContinuousTranslationEvaluator(self.config)
        test_metrics = evaluator.evaluate_model(
            model=model,
            test_dataset=test_dataset if len(test_dataset) > 0 else dev_dataset,
            tokenizer=tokenizer,
            device=str(self.device),
        )
        evaluator.save_evaluation_report(
            metrics=test_metrics,
            notes=f"Trained for {epochs} epochs on iSign / ISLTranslate subset. Best Val Loss: {best_val_loss:.4f}.",
        )
        print(f"[Trainer] Held-out test evaluation completed: {test_metrics}")

        return model, tokenizer, test_metrics
