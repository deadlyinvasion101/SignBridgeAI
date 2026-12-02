"""SignBridge AI — Conversational Pilot Model Sanity Test.

Validates the two-stage conversational translation architecture:
- Stage A: 300-D Face-Free Visual Pose -> ISL Gloss Sequence (CTC)
- Stage B: ISL Gloss Sequence -> English Sentence (Seq2Seq Attention)

Tests:
1. Manifest & dataset loading with ConversationalPilotDataset.
2. Batch collation with variable-length 300-D visual sequences and masks.
3. Overfitting sanity check on a small training subset to verify optimization convergence.
4. Generalization inspection on held-out test split (strictly excluded from training).
5. Ground truth vs predicted gloss and English sentence logging.
"""

import json
from pathlib import Path
import random
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

from SignBridgeAI.src.conversational import (
    ConversationalPilotDataset,
    ConversationalVocab,
    collate_conversational_pilot,
    VisualToGlossCTCModel,
    GlossToEnglishSeq2Seq,
    TwoStageConversationalPipeline,
)

def run_sanity_test():
    print("=" * 70)
    print("SignBridge AI — P12.1 Conversational Grounding Pilot Sanity Test")
    print("=" * 70)

    # Set deterministic seed
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    manifest_path = project_root / "datasets" / "metadata" / "conversational_pilot_manifest.csv"
    assert manifest_path.exists(), f"Manifest not found at {manifest_path}"

    # 1. Load full datasets and initialize vocabs
    train_dataset = ConversationalPilotDataset(manifest_path, split="train")
    test_dataset = ConversationalPilotDataset(
        manifest_path,
        split="test",
        gloss_vocab=train_dataset.gloss_vocab,
        text_vocab=train_dataset.text_vocab,
    )

    gloss_vocab = train_dataset.gloss_vocab
    english_vocab = train_dataset.text_vocab

    print(f"\n[1] Dataset & Vocabulary Verification:")
    print(f" - Train samples: {len(train_dataset)}")
    print(f" - Test samples:  {len(test_dataset)}")
    print(f" - Gloss vocabulary size: {len(gloss_vocab)} tokens: {gloss_vocab.itos}")
    print(f" - English vocabulary size: {len(english_vocab)} tokens: {english_vocab.itos}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=len(train_dataset),
        shuffle=False,
        collate_fn=collate_conversational_pilot,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=len(test_dataset),
        shuffle=False,
        collate_fn=collate_conversational_pilot,
    )

    batch_train = next(iter(train_loader))
    batch_test = next(iter(test_loader))

    print(f"\n[2] Collation Check:")
    print(f" - Train Features shape: {batch_train['features'].shape}")
    print(f" - Train Gloss IDs shape: {batch_train['gloss_ids'].shape}")
    print(f" - Train English IDs shape: {batch_train['text_ids'].shape}")
    print(f" - Train Feature lengths: {batch_train['lengths'].tolist()}")
    print(f" - Train Gloss lengths: {batch_train['gloss_lengths'].tolist()}")

    # 2. Instantiate Models
    stage_a = VisualToGlossCTCModel(
        input_dim=300,
        d_model=128,
        nhead=4,
        num_encoder_layers=2,
        dim_feedforward=256,
        dropout=0.0,  # Zero dropout for overfitting test
        vocab_size=len(gloss_vocab),
        blank_id=gloss_vocab.pad_id,
    ).to(device)

    stage_b = GlossToEnglishSeq2Seq(
        gloss_vocab_size=len(gloss_vocab),
        english_vocab_size=len(english_vocab),
        embed_dim=64,
        hidden_dim=128,
        attn_dim=64,
        dropout=0.0,
        pad_id=english_vocab.pad_id,
        sos_id=english_vocab.sos_id,
        eos_id=english_vocab.eos_id,
    ).to(device)

    pipeline = TwoStageConversationalPipeline(
        visual_model=stage_a,
        translation_model=stage_b,
        gloss_vocab=gloss_vocab,
        english_vocab=english_vocab,
    ).to(device)

    optimizer = torch.optim.AdamW(pipeline.parameters(), lr=1e-3, weight_decay=1e-4)

    # 3. Overfit Small Subset Check
    print("\n[3] Overfitting Convergence Check (50 epochs):")
    epochs = 50
    history = []

    features = batch_train["features"].to(device)
    lengths = batch_train["lengths"].to(device)
    mask = batch_train["feature_mask"].to(device)
    gloss_ids = batch_train["gloss_ids"].to(device)
    gloss_lengths = batch_train["gloss_lengths"].to(device)
    text_ids = batch_train["text_ids"].to(device)

    pipeline.train()
    for ep in range(1, epochs + 1):
        optimizer.zero_grad()
        losses = pipeline(
            features=features,
            feature_lengths=lengths,
            feature_mask=mask,
            target_gloss_ids=gloss_ids,
            target_gloss_lengths=gloss_lengths,
            target_english_ids=text_ids,
            teacher_forcing_ratio=1.0,
        )
        total_loss = losses["total_loss"]
        stage_a_loss = losses["stage_a_loss"]
        stage_b_loss = losses["stage_b_loss"]

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(pipeline.parameters(), 1.0)
        optimizer.step()

        history.append({
            "epoch": ep,
            "total_loss": round(total_loss.item(), 4),
            "stage_a_loss": round(stage_a_loss.item(), 4),
            "stage_b_loss": round(stage_b_loss.item(), 4),
        })

        if ep % 5 == 0 or ep == 1:
            print(f" Epoch {ep:02d}/{epochs} | Total Loss: {total_loss.item():.4f} "
                  f"(Stage A CTC: {stage_a_loss.item():.4f}, Stage B Seq2Seq: {stage_b_loss.item():.4f})")

    # 4. Evaluate on Train Batch (Memorization / Learning verification)
    pipeline.eval()
    train_preds = pipeline.translate(features, lengths, mask)

    print("\n" + "=" * 70)
    print("[4] Train Batch Qualitative Alignment (Memorization & Grounding Check):")
    print("=" * 70)
    for i, pred in enumerate(train_preds):
        s_id = batch_train["sample_ids"][i]
        true_g = batch_train["isl_glosses"][i]
        pred_g = pred["predicted_gloss"]
        true_e = batch_train["english_translations"][i]
        pred_e = pred["predicted_english"]
        print(f"Sample: {s_id}")
        print(f"  True Gloss:      {true_g}")
        print(f"  Pred Gloss:      {pred_g}")
        print(f"  True English:    {true_e}")
        print(f"  Pred English:    {pred_e}")
        print("-" * 50)

    # 5. Evaluate on Held-out Test Batch
    test_features = batch_test["features"].to(device)
    test_lengths = batch_test["lengths"].to(device)
    test_mask = batch_test["feature_mask"].to(device)
    test_preds = pipeline.translate(test_features, test_lengths, test_mask)

    print("\n" + "=" * 70)
    print("[5] Held-out Test Set Alignment (Unseen Signer / Unseen Performance Check):")
    print("=" * 70)
    for i, pred in enumerate(test_preds):
        s_id = batch_test["sample_ids"][i]
        true_g = batch_test["isl_glosses"][i]
        pred_g = pred["predicted_gloss"]
        true_e = batch_test["english_translations"][i]
        pred_e = pred["predicted_english"]
        print(f"Test Sample: {s_id} ({batch_test['signer_ids'][i]}, {batch_test['camera_views'][i]})")
        print(f"  True Gloss:      {true_g}")
        print(f"  Pred Gloss:      {pred_g}")
        print(f"  True English:    {true_e}")
        print(f"  Pred English:    {pred_e}")
        print("-" * 50)

    # 6. Save Sanity Test Artifact
    logs_dir = project_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    report_data = {
        "device": str(device),
        "manifest_path": str(manifest_path),
        "train_samples": len(train_dataset),
        "test_samples": len(test_dataset),
        "gloss_vocab_size": len(gloss_vocab),
        "english_vocab_size": len(english_vocab),
        "initial_loss": history[0],
        "final_loss": history[-1],
        "loss_history": history,
        "train_samples_results": [
            {
                "sample_id": batch_train["sample_ids"][i],
                "true_gloss": batch_train["isl_glosses"][i],
                "pred_gloss": train_preds[i]["predicted_gloss"],
                "true_english": batch_train["english_translations"][i],
                "pred_english": train_preds[i]["predicted_english"],
            }
            for i in range(len(train_preds))
        ],
        "test_samples_results": [
            {
                "sample_id": batch_test["sample_ids"][i],
                "signer_id": batch_test["signer_ids"][i],
                "camera_view": batch_test["camera_views"][i],
                "true_gloss": batch_test["isl_glosses"][i],
                "pred_gloss": test_preds[i]["predicted_gloss"],
                "true_english": batch_test["english_translations"][i],
                "pred_english": test_preds[i]["predicted_english"],
            }
            for i in range(len(test_preds))
        ],
    }

    report_file = logs_dir / "conversational_pilot_sanity_test_results.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    print(f"\n[6] Saved sanity test report to: {report_file}")
    print("Sanity test completed successfully!")

if __name__ == "__main__":
    run_sanity_test()
