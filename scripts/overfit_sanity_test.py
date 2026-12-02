"""SignBridge AI — Continuous Translation Overfitting Sanity Test.

Trains a diagnostic model on 24 training examples to verify whether the
sequence-to-sequence neural architecture, attention mechanism, and tokenizer
can successfully memorize and reproduce continuous sign-to-English translations.
"""

from pathlib import Path
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))

from SignBridgeAI.src.continuous_translation import (
    ContinuousTranslationConfig,
    ContinuousSignDataset,
    ContinuousSignToEnglishModel,
    WordTokenizer,
    collate_continuous_signs,
    ContinuousTranslationEvaluator,
)


def run_overfit_test(num_samples: int = 24, epochs: int = 60, lr: float = 3e-3):
    print("=" * 70)
    print("SignBridge AI — Overfitting Sanity Test (16–32 samples)")
    print("=" * 70)

    config = ContinuousTranslationConfig()
    config.dropout = 0.05  # Low dropout to allow memorization
    config.batch_size = 8
    device = torch.device(config.device)
    print(f"[Sanity Test] Running on device: {device}")
    print(f"[Sanity Test] Input feature dimension: {config.input_feature_dim} (300-D, zero nose, zero face)")

    # 1. Load manifest and select N training samples
    manifest_path = config.dataset_dir / "manifest_subset.csv"
    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].head(num_samples).reset_index(drop=True)
    print(f"[Sanity Test] Selected {len(train_df)} training samples for memorization check.")

    # 2. Build tokenizer on these samples
    texts = train_df["text"].dropna().tolist()
    tokenizer = WordTokenizer(max_vocab_size=500, min_freq=1)
    tokenizer.build_vocab(texts)
    print(f"[Sanity Test] Vocabulary size: {len(tokenizer)} tokens.")

    # 3. Create dataset & loader
    dataset = ContinuousSignDataset(
        manifest_df=train_df,
        tokenizer=tokenizer,
        config=config,
        cache_features=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        collate_fn=collate_continuous_signs,
    )

    # 4. Instantiate Model
    model = ContinuousSignToEnglishModel(vocab_size=len(tokenizer), config=config)
    model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=WordTokenizer.PAD_ID)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(config.use_amp and device.type == "cuda"))

    print(f"\n[Sanity Test] Training for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        tf_ratio = max(0.4, 1.0 - (epoch / epochs) * 0.5)

        for batch in loader:
            features = batch["features"].to(device)
            targets = batch["targets"].to(device)
            masks = batch["feature_mask"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(config.use_amp and device.type == "cuda")):
                logits = model(features, targets, feature_mask=masks, teacher_forcing_ratio=tf_ratio)
                shift_logits = logits[:, 1:, :].contiguous().view(-1, len(tokenizer))
                shift_targets = targets[:, 1:].contiguous().view(-1)
                loss = criterion(shift_logits, shift_targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            steps += 1

        avg_loss = total_loss / max(1, steps)
        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(f"  Epoch [{epoch:02d}/{epochs:02d}] — Loss: {avg_loss:.4f} (TF: {tf_ratio:.2f})")

    # 5. Diagnostic Evaluation: Test Reproduction on the Same 24 Samples
    print("\n[Sanity Test] Checking Autoregressive Generation on Training Samples (Greedy Decoding)...")
    model.eval()
    predictions = []
    references = []

    with torch.no_grad():
        for idx in range(min(10, len(dataset))):
            sample = dataset[idx]
            feat = sample["features"].to(device)
            ref = sample["text"]
            pred_ids = model.translate(
                feat,
                max_length=config.max_target_tokens,
                sos_id=WordTokenizer.SOS_ID,
                eos_id=WordTokenizer.EOS_ID,
            )
            pred = tokenizer.decode(pred_ids, remove_special_tokens=True)
            predictions.append(pred)
            references.append(ref)
            print(f"\nSample #{idx+1} [ID: {sample['id']}]:")
            print(f"  Target Reference : {ref}")
            print(f"  Model Prediction : {pred}")

    # Evaluate metrics on all training samples
    all_preds = []
    all_refs = []
    with torch.no_grad():
        for idx in range(len(dataset)):
            sample = dataset[idx]
            feat = sample["features"].to(device)
            pred_ids = model.translate(
                feat,
                max_length=config.max_target_tokens,
                sos_id=WordTokenizer.SOS_ID,
                eos_id=WordTokenizer.EOS_ID,
            )
            all_preds.append(tokenizer.decode(pred_ids, remove_special_tokens=True))
            all_refs.append(sample["text"])

    evaluator = ContinuousTranslationEvaluator(config)
    overfit_metrics = evaluator.calculate_metrics(all_preds, all_refs)
    print("\n" + "=" * 70)
    print(f"[Sanity Test] Overfitting Verification Result: {overfit_metrics}")
    print("=" * 70)

    # Save diagnostic test checkpoint (separate from pilot checkpoint)
    diag_ckpt = config.checkpoint_dir / "continuous_translation_overfit_test.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metrics": overfit_metrics,
            "vocab_size": len(tokenizer),
        },
        diag_ckpt,
    )
    print(f"[Sanity Test] Saved diagnostic checkpoint to {diag_ckpt}")
    return overfit_metrics


if __name__ == "__main__":
    run_overfit_test(num_samples=24, epochs=60, lr=3e-3)
