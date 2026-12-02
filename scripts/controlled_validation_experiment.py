"""SignBridge AI — Controlled Validation Experiment for Visual Grounding Fixes.

Evaluates the corrected pipeline:
1. True sequence length packing (pack_padded_sequence) & unpadded hidden state extraction.
2. Temperature-scaled Bahdanau attention with valid temporal masking.
3. Clamped shoulder-width normalization.
4. Input sensitivity: Original vs Shuffled vs Substituted.
5. Encoder variance and pairwise cosine similarity.
6. Attention distribution across valid temporal frames.
"""

import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig
from SignBridgeAI.src.continuous_translation.dataset import (
    ContinuousSignDataset,
    SentencePieceTokenizer,
    collate_continuous_signs,
)
from SignBridgeAI.src.continuous_translation.model import ContinuousSignToEnglishModel


def run_controlled_validation():
    config = ContinuousTranslationConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== CONTROLLED VALIDATION EXPERIMENT ===")
    print(f"Device: {device}")

    # Load tokenizer
    spm_path = config.checkpoint_dir / "spm_bpe_5k.model"
    tokenizer = SentencePieceTokenizer(spm_path)
    vocab_size = len(tokenizer)

    # Load manifest and select 48 diverse samples across 12 videos (36 train, 12 test)
    manifest_path = config.dataset_dir / "manifest_5k.csv"
    df = pd.read_csv(manifest_path)

    # Pick 8 train videos and 4 test videos
    train_vids = df[df["split"] == "train"]["video_ref"].drop_duplicates().tolist()[:8]
    test_vids = df[df["split"] == "test"]["video_ref"].drop_duplicates().tolist()[:4]

    train_sub = df[df["video_ref"].isin(train_vids)].groupby("video_ref").head(5).copy()
    test_sub = df[df["video_ref"].isin(test_vids)].groupby("video_ref").head(3).copy()

    train_sub["split"] = "train"
    test_sub["split"] = "test"
    exp_df = pd.concat([train_sub, test_sub], ignore_index=True)
    print(f"Selected {len(train_sub)} train samples ({len(train_vids)} videos) and {len(test_sub)} test samples ({len(test_vids)} videos).")

    # Datasets
    train_dataset = ContinuousSignDataset(exp_df, tokenizer, config, split="train", cache_features=True)
    test_dataset = ContinuousSignDataset(exp_df, tokenizer, config, split="test", cache_features=True)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_continuous_signs)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, collate_fn=collate_continuous_signs)

    # Model with corrected pipeline
    model = ContinuousSignToEnglishModel(vocab_size=vocab_size, config=config)
    model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.PAD_ID, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Train for 25 epochs
    print("\nTraining controlled model with packed sequence encoder & temperature-scaled attention for 25 epochs...")
    t0 = time.time()
    for epoch in range(1, 26):
        model.train()
        total_loss = 0.0
        steps = 0
        tf_ratio = max(0.20, 0.70 - (epoch / 25.0) * 0.50)

        for batch in train_loader:
            feats = batch["features"].to(device)
            tgts = batch["targets"].to(device)
            masks = batch["feature_mask"].to(device)

            optimizer.zero_grad()
            logits = model(feats, tgts, feature_mask=masks, teacher_forcing_ratio=tf_ratio)
            shift_logits = logits[:, 1:, :].contiguous().view(-1, vocab_size)
            shift_tgts = tgts[:, 1:].contiguous().view(-1)
            loss = criterion(shift_logits, shift_tgts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += loss.item()
            steps += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch [{epoch:02d}/25] — Train Loss: {total_loss/max(1, steps):.4f} | TF: {tf_ratio:.2f}")

    train_time = time.time() - t0
    print(f"Controlled training completed in {train_time:.1f}s.")

    # Save controlled diagnostic checkpoint
    diag_ckpt_path = config.checkpoint_dir / "continuous_translation_controlled_val.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "config": config,
    }, diag_ckpt_path)
    print(f"Saved diagnostic checkpoint to: {diag_ckpt_path}")

    # =========================================================================
    # Evaluation: Measure Encoder Variance, Attention Spread, and Sensitivity
    # =========================================================================
    model.eval()
    print("\n=== MEASURING VISUAL GROUNDING & ENCODER REPRESENTATIONS ===")

    test_samples = []
    encoder_summaries = []
    encoder_variances = []

    with torch.no_grad():
        for i in range(len(test_dataset)):
            sample = test_dataset[i]
            feats = sample["features"].to(device) # [T, 300]
            T = feats.shape[0]
            mask = torch.ones((1, T), dtype=torch.bool, device=device)

            # 1. Encoder representation
            enc_out, hidden = model.encoder(feats.unsqueeze(0), mask=mask)
            mean_enc = enc_out.mean(dim=1).squeeze(0)
            var_enc = enc_out.var(dim=1).mean().item()
            encoder_summaries.append(mean_enc)
            encoder_variances.append(var_enc)

            # 2. Attention distribution across valid frames at step 1
            token = torch.tensor([tokenizer.SOS_ID], device=device, dtype=torch.long)
            attn_step1 = model.decoder.attention(hidden, enc_out, mask=mask).squeeze(0) # [T]
            peak_pos = int(attn_step1.argmax().item())
            peak_val = float(attn_step1.max().item())
            entropy = -float((attn_step1 * torch.log(attn_step1 + 1e-12)).sum().item())
            norm_entropy = entropy / np.log(T)

            # 3. Input sensitivity tests
            # Original
            pred_orig = tokenizer.decode(model.translate(feats, feature_mask=mask, max_length=25))
            
            # Shuffled
            perm = np.random.permutation(T)
            pred_shuf = tokenizer.decode(model.translate(feats[perm], feature_mask=mask, max_length=25))
            
            # Substituted (next test sample)
            next_sample = test_dataset[(i + 1) % len(test_dataset)]
            next_feats = next_sample["features"].to(device)
            next_mask = torch.ones((1, next_feats.shape[0]), dtype=torch.bool, device=device)
            pred_sub = tokenizer.decode(model.translate(next_feats, feature_mask=next_mask, max_length=25))

            test_samples.append({
                "id": sample["id"],
                "text": sample["text"],
                "T": T,
                "peak_pos": peak_pos,
                "peak_val": round(peak_val, 4),
                "norm_entropy": round(norm_entropy, 4),
                "is_final_frame": peak_pos == T - 1,
                "original": pred_orig,
                "shuffled": pred_shuf,
                "substituted": pred_sub,
                "match_shuf": pred_orig == pred_shuf,
                "match_sub": pred_orig == pred_sub,
            })

    # Pairwise cosine similarity among test videos
    enc_tensor = torch.stack(encoder_summaries, dim=0)
    enc_norm = F.normalize(enc_tensor, p=2, dim=-1)
    cos_mat = torch.mm(enc_norm, enc_norm.t()).cpu().numpy()
    mask_diag = ~np.eye(len(test_dataset), dtype=bool)
    off_diag_sims = cos_mat[mask_diag]

    # Metrics
    mean_temp_var = float(np.mean(encoder_variances))
    avg_cos_sim = float(off_diag_sims.mean())
    shuf_match_pct = float(np.mean([s["match_shuf"] for s in test_samples]) * 100)
    sub_match_pct = float(np.mean([s["match_sub"] for s in test_samples]) * 100)
    final_frame_sink_pct = float(np.mean([s["is_final_frame"] for s in test_samples]) * 100)
    avg_attn_entropy = float(np.mean([s["norm_entropy"] for s in test_samples]))

    print("\n--- CONTROLLED EXPERIMENT RESULTS ---")
    print(f"Mean temporal variance per video    : {mean_temp_var:.4f}  (Baseline was 0.0036)")
    print(f"Average pairwise cosine similarity   : {avg_cos_sim:.4f}  (Baseline was 0.9963)")
    print(f"Original == Shuffled match rate      : {shuf_match_pct:.1f}%  (Baseline was 95.0%)")
    print(f"Original == Substituted match rate   : {sub_match_pct:.1f}%  (Baseline was 90.0%)")
    print(f"Attention final-frame sink rate      : {final_frame_sink_pct:.1f}%  (Baseline was 100.0%)")
    print(f"Normalized attention entropy ratio   : {avg_attn_entropy:.4f}")

    print("\n--- Qualitative Predictions on Held-Out Samples ---")
    for s in test_samples[:5]:
        print(f"\nID: {s['id']} (T={s['T']}, Peak={s['peak_pos']}, PeakVal={s['peak_val']:.3f}, Sink={s['is_final_frame']})")
        print(f"  Ref        : {s['text']}")
        print(f"  Original   : {s['original']}")
        print(f"  Shuffled   : {s['shuffled']}")
        print(f"  Substituted: {s['substituted']}")

    report = {
        "mean_temporal_variance": mean_temp_var,
        "baseline_temporal_variance": 0.0036,
        "average_pairwise_cosine_similarity": avg_cos_sim,
        "baseline_cosine_similarity": 0.9963,
        "shuffled_match_percent": shuf_match_pct,
        "baseline_shuffled_match_percent": 95.0,
        "substituted_match_percent": sub_match_pct,
        "baseline_substituted_match_percent": 90.0,
        "final_frame_sink_percent": final_frame_sink_pct,
        "baseline_final_frame_sink_percent": 100.0,
        "average_attention_entropy_ratio": avg_attn_entropy,
        "samples": test_samples
    }

    out_path = project_root / "logs" / "controlled_validation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved controlled validation report to: {out_path}")
    return report


if __name__ == "__main__":
    run_controlled_validation()
