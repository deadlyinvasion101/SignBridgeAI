"""SignBridge AI — P12.2 Controlled Training & Generalization Experiment.

Evaluates the two-stage conversational translation architecture on expanded multi-signer data:
1. Builds vocabularies strictly from Train partition.
2. Computes and audits OOV rates on Val and Test partitions.
3. Trains Stage A (Visual -> Gloss CTC) on Train signers (Signers 1-5 + ISLVT train).
4. Evaluates Stage A gloss prediction on Unseen Native Deaf Signer 7.
5. Trains Stage B (Gloss -> English Seq2Seq Attention) on verified pairs.
6. Evaluates End-to-End inference with confidence-based abstention on held-out test sets.
7. Logs all metrics to logs/p12_2_experiment_results.json.
"""

import json
from pathlib import Path
import random
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

from SignBridgeAI.src.conversational import (
    ConversationalVocab,
    ConversationalPilotDataset,
    collate_conversational_pilot,
    VisualToGlossCTCModel,
    GlossToEnglishSeq2Seq,
    TwoStageConversationalPipeline,
)

def run_experiment():
    print("=" * 75)
    print("SignBridge AI — Phase 12.2 Controlled Training & Evaluation Experiment")
    print("=" * 75)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    manifest_path = project_root / "datasets" / "metadata" / "conversational_manifest.csv"
    assert manifest_path.exists(), f"Manifest not found: {manifest_path}"

    # 1. Build Vocabularies strictly from Training Split Only
    full_df = pd.read_csv(manifest_path)
    train_df = full_df[full_df["split"] == "train"]
    val_df = full_df[full_df["split"] == "val"]
    test_df = full_df[full_df["split"] == "test"]

    print(f"\n[1] Manifest Split Overview:")
    print(f" - Total samples: {len(full_df)}")
    print(f" - Train samples: {len(train_df)}")
    print(f" - Val samples:   {len(val_df)}")
    print(f" - Test samples:  {len(test_df)}")

    # Extract tokens from Train ONLY
    train_gloss_tokens = []
    for g in train_df["isl_gloss"].dropna().astype(str):
        train_gloss_tokens.extend(g.strip().split())
    gloss_vocab = ConversationalVocab(train_gloss_tokens)

    train_text_tokens = []
    for t in train_df["english_translation"].dropna().astype(str):
        train_text_tokens.extend(t.strip().lower().split())
    english_vocab = ConversationalVocab(train_text_tokens)

    print(f"\n[2] Vocabulary Audit (Fitted on Train Split Only):")
    print(f" - Gloss Vocab Size: {len(gloss_vocab)} tokens: {gloss_vocab.itos}")
    print(f" - English Vocab Size: {len(english_vocab)} tokens: {english_vocab.itos}")

    # Calculate OOV statistics
    def calc_oov(tokens, vocab):
        oov = [t for t in tokens if t not in vocab.stoi]
        rate = (len(oov) / max(len(tokens), 1)) * 100
        return len(oov), len(tokens), rate, set(oov)

    val_gloss_tokens = [t for g in val_df["isl_gloss"].dropna().astype(str) for t in g.strip().split()]
    val_text_tokens = [t for t in val_df["english_translation"].dropna().astype(str) for t in t.strip().lower().split()]

    test_gloss_tokens = [t for g in test_df["isl_gloss"].dropna().astype(str) for t in g.strip().split()]
    test_text_tokens = [t for t in test_df["english_translation"].dropna().astype(str) for t in t.strip().lower().split()]

    vg_oov_cnt, vg_tot, vg_rate, vg_types = calc_oov(val_gloss_tokens, gloss_vocab)
    vt_oov_cnt, vt_tot, vt_rate, vt_types = calc_oov(val_text_tokens, english_vocab)

    tg_oov_cnt, tg_tot, tg_rate, tg_types = calc_oov(test_gloss_tokens, gloss_vocab)
    tt_oov_cnt, tt_tot, tt_rate, tt_types = calc_oov(test_text_tokens, english_vocab)

    print(f"\n[3] OOV Rate Analysis (Target Targets NOT leaked into Vocab):")
    print(f" - Val Gloss OOV:  {vg_oov_cnt}/{vg_tot} ({vg_rate:.1f}%) | Types: {vg_types}")
    print(f" - Val Text OOV:   {vt_oov_cnt}/{vt_tot} ({vt_rate:.1f}%) | Types: {vt_types}")
    print(f" - Test Gloss OOV: {tg_oov_cnt}/{tg_tot} ({tg_rate:.1f}%) | Types: {tg_types}")
    print(f" - Test Text OOV:  {tt_oov_cnt}/{tt_tot} ({tt_rate:.1f}%) | Types: {tt_types}")

    # 2. Datasets & DataLoaders
    train_dataset = ConversationalPilotDataset(manifest_path, split="train", gloss_vocab=gloss_vocab, text_vocab=english_vocab)
    val_dataset = ConversationalPilotDataset(manifest_path, split="val", gloss_vocab=gloss_vocab, text_vocab=english_vocab)
    test_dataset = ConversationalPilotDataset(manifest_path, split="test", gloss_vocab=gloss_vocab, text_vocab=english_vocab)

    train_loader = DataLoader(train_dataset, batch_size=len(train_dataset), shuffle=False, collate_fn=collate_conversational_pilot)
    val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False, collate_fn=collate_conversational_pilot)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=False, collate_fn=collate_conversational_pilot)

    batch_train = next(iter(train_loader))
    batch_val = next(iter(val_loader))
    batch_test = next(iter(test_loader))

    # 3. Model Setup
    stage_a = VisualToGlossCTCModel(
        input_dim=300,
        d_model=128,
        nhead=4,
        num_encoder_layers=2,
        dim_feedforward=256,
        dropout=0.05,
        vocab_size=len(gloss_vocab),
        blank_id=gloss_vocab.pad_id,
    ).to(device)

    stage_b = GlossToEnglishSeq2Seq(
        gloss_vocab_size=len(gloss_vocab),
        english_vocab_size=len(english_vocab),
        embed_dim=64,
        hidden_dim=128,
        attn_dim=64,
        dropout=0.05,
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

    # 4. Controlled Training Loop (50 epochs)
    print("\n[4] Running Controlled Training Loop (50 epochs):")
    epochs = 50
    history = []

    feat_tr = batch_train["features"].to(device)
    lens_tr = batch_train["lengths"].to(device)
    mask_tr = batch_train["feature_mask"].to(device)
    g_ids_tr = batch_train["gloss_ids"].to(device)
    g_lens_tr = batch_train["gloss_lengths"].to(device)
    e_ids_tr = batch_train["text_ids"].to(device)

    for ep in range(1, epochs + 1):
        pipeline.train()
        optimizer.zero_grad()
        out = pipeline(
            features=feat_tr,
            feature_lengths=lens_tr,
            feature_mask=mask_tr,
            target_gloss_ids=g_ids_tr,
            target_gloss_lengths=g_lens_tr,
            target_english_ids=e_ids_tr,
            teacher_forcing_ratio=0.8,
        )
        total_loss = out["total_loss"]
        stage_a_loss = out["stage_a_loss"]
        stage_b_loss = out["stage_b_loss"]

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(pipeline.parameters(), 1.0)
        optimizer.step()

        history.append({
            "epoch": ep,
            "total_loss": round(total_loss.item(), 4),
            "stage_a_loss": round(stage_a_loss.item(), 4),
            "stage_b_loss": round(stage_b_loss.item(), 4),
        })

        if ep % 10 == 0 or ep == 1:
            print(f" Epoch {ep:02d}/{epochs} | Total Loss: {total_loss.item():.4f} "
                  f"(Stage A CTC: {stage_a_loss.item():.4f}, Stage B: {stage_b_loss.item():.4f})")

    # 5. Evaluate on Unseen Native Deaf Signer 7 (ISL-CSLTR) and Held-Out Test Set
    pipeline.eval()
    feat_te = batch_test["features"].to(device)
    lens_te = batch_test["lengths"].to(device)
    mask_te = batch_test["feature_mask"].to(device)

    test_preds = pipeline.translate(feat_te, lens_te, mask_te, confidence_threshold=0.30)

    print("\n" + "=" * 75)
    print("[5] Test Partition Evaluation (Unseen Signer 7 & Held-Out Sentences):")
    print("=" * 75)
    test_eval_table = []
    for i, pred in enumerate(test_preds):
        s_id = batch_test["sample_ids"][i]
        src = batch_test["dataset_sources"][i]
        signer = batch_test["signer_ids"][i]
        cam = batch_test["camera_views"][i]
        t_g = batch_test["isl_glosses"][i]
        p_g = pred["predicted_gloss"]
        t_e = batch_test["english_translations"][i]
        p_e = pred["predicted_english"]
        conf = pred["confidence"]
        abst = pred["abstained"]

        print(f"Sample: {s_id} [{src} | {signer} | {cam}]")
        print(f"  True Gloss:      {t_g}")
        print(f"  Pred Gloss:      {p_g if p_g else '[NONE]'}")
        print(f"  Confidence:      {conf:.4f} (Abstained: {abst})")
        print(f"  True English:    {t_e}")
        print(f"  Pred English:    {p_e}")
        print("-" * 60)

        test_eval_table.append({
            "sample_id": s_id,
            "dataset_source": src,
            "signer_id": signer,
            "camera_view": cam,
            "true_gloss": t_g,
            "pred_gloss": p_g,
            "confidence": conf,
            "abstained": abst,
            "true_english": t_e,
            "pred_english": p_e,
        })

    # 6. Evaluate Stage B Compositionality on Unseen Gloss Combinations
    print("\n" + "=" * 75)
    print("[6] Stage B Compositional Generalization on Unseen Gloss Pairs:")
    print("=" * 75)
    # Test novel combinations of known training glosses
    test_combos = [
        ("BABY SICK", "baby is sick"),
        ("YOU HUNGRY", "are you hungry / you are hungry"),
        ("WATER CUTE", "water is cute"),
    ]
    compositional_results = []
    for g_str, expected in test_combos:
        g_ids = gloss_vocab.encode(g_str, add_special=False)
        g_tensor = torch.tensor([g_ids], dtype=torch.long, device=device)
        g_mask = g_tensor != gloss_vocab.pad_id
        dec = stage_b.decode_greedy(g_tensor, gloss_mask=g_mask, vocab=english_vocab)
        pred_sent = dec[0][0]
        print(f"Input Gloss:    {g_str}")
        print(f"Expected Semantics: {expected}")
        print(f"Decoded English:    {pred_sent}")
        print("-" * 40)
        compositional_results.append({
            "input_gloss": g_str,
            "expected_semantics": expected,
            "decoded_english": pred_sent,
        })

    # 7. Save Artifact JSON
    logs_dir = project_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    report_data = {
        "manifest_path": str(manifest_path),
        "total_samples": len(full_df),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "gloss_vocab_size": len(gloss_vocab),
        "english_vocab_size": len(english_vocab),
        "oov_statistics": {
            "val_gloss_oov_rate_pct": round(vg_rate, 2),
            "val_text_oov_rate_pct": round(vt_rate, 2),
            "test_gloss_oov_rate_pct": round(tg_rate, 2),
            "test_text_oov_rate_pct": round(tt_rate, 2),
            "val_gloss_oov_types": list(vg_types),
            "val_text_oov_types": list(vt_types),
            "test_gloss_oov_types": list(tg_types),
            "test_text_oov_types": list(tt_types),
        },
        "training_history": {
            "initial_loss": history[0],
            "final_loss": history[-1],
        },
        "test_evaluation": test_eval_table,
        "compositional_generalization": compositional_results,
    }

    report_path = logs_dir / "p12_2_experiment_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    print(f"\nSaved P12.2 experiment report to: {report_path}")
    print("Experiment completed successfully!")

if __name__ == "__main__":
    run_experiment()
