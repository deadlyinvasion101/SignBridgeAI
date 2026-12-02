"""SignBridge AI — P8: Comprehensive Validation of Corrected Continuous Translation Model.

Performs:
1. Evaluation of the corrected model on the full 513-sample held-out test split.
2. Computation of BLEU-1, BLEU-2, BLEU-3, BLEU-4, ROUGE-L, chrF, test loss, and val loss.
3. Collection of 25 reference vs prediction qualitative examples.
4. Comprehensive visual grounding recheck:
   - Original vs Shuffled vs Substituted vs Reversed vs Zeroed inputs.
   - Encoder cosine similarity before and after mean-centering.
   - Between-video vs within-video representation variance.
   - Attention entropy and temporal distribution across frames.
   - Decoder output logit divergence (JS divergence / KL divergence).
"""

import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig
from SignBridgeAI.src.continuous_translation.dataset import (
    ContinuousSignDataset,
    SentencePieceTokenizer,
    collate_continuous_signs,
)
from SignBridgeAI.src.continuous_translation.evaluate import ContinuousTranslationEvaluator
from SignBridgeAI.src.continuous_translation.model import ContinuousSignToEnglishModel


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


def evaluate_p8():
    config = ContinuousTranslationConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SIGNBRIDGE AI — P8 COMPREHENSIVE VALIDATION ===")
    print(f"Device: {device}")

    # 1. Verify and Load Tokenizer
    spm_path = config.checkpoint_dir / "spm_bpe_5k.model"
    assert spm_path.exists(), f"Tokenizer model missing at: {spm_path}"
    tokenizer = SentencePieceTokenizer(spm_path)
    vocab_size = len(tokenizer)
    print(f"[Tokenizer] SentencePiece BPE Model: {spm_path}")
    print(f"[Tokenizer] Vocabulary Size: {vocab_size}")

    # 2. Verify and Load Corrected Checkpoint
    ckpt_path = config.checkpoint_dir / "continuous_translation_controlled_val.pt"
    assert ckpt_path.exists(), f"Checkpoint missing at: {ckpt_path}"
    ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"[Checkpoint] Loaded from: {ckpt_path}")
    print(f"[Checkpoint] Metadata keys: {list(ckpt_data.keys())}")

    model = ContinuousSignToEnglishModel(vocab_size=vocab_size, config=config)
    model.load_state_dict(ckpt_data["model_state_dict"])
    model.to(device)
    model.eval()

    # 3. Load Dataset Splits
    manifest_path = config.dataset_dir / "manifest_5k.csv"
    manifest_df = pd.read_csv(manifest_path)
    print(f"[Dataset] Manifest loaded: {len(manifest_df)} total rows across 234 source videos.")

    dev_dataset = ContinuousSignDataset(manifest_df, tokenizer, config, split="dev", cache_features=True)
    test_dataset = ContinuousSignDataset(manifest_df, tokenizer, config, split="test", cache_features=True)
    print(f"[Dataset] Dev split samples : {len(dev_dataset)}")
    print(f"[Dataset] Test split samples: {len(test_dataset)}")

    dev_loader = DataLoader(dev_dataset, batch_size=16, shuffle=False, collate_fn=collate_continuous_signs)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=collate_continuous_signs)

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.PAD_ID)

    # 4. Measure Validation Loss and Test Loss
    print("\n--- Evaluating Validation and Test Losses ---")
    val_loss = 0.0
    val_steps = 0
    with torch.no_grad():
        for batch in dev_loader:
            feats = batch["features"].to(device)
            tgts = batch["targets"].to(device)
            mask = batch["feature_mask"].to(device)
            logits = model(feats, tgts, feature_mask=mask, teacher_forcing_ratio=0.0)
            loss = criterion(logits[:, 1:].reshape(-1, vocab_size), tgts[:, 1:].reshape(-1))
            val_loss += loss.item()
            val_steps += 1
    val_loss /= max(1, val_steps)

    test_loss = 0.0
    test_steps = 0
    with torch.no_grad():
        for batch in test_loader:
            feats = batch["features"].to(device)
            tgts = batch["targets"].to(device)
            mask = batch["feature_mask"].to(device)
            logits = model(feats, tgts, feature_mask=mask, teacher_forcing_ratio=0.0)
            loss = criterion(logits[:, 1:].reshape(-1, vocab_size), tgts[:, 1:].reshape(-1))
            test_loss += loss.item()
            test_steps += 1
    test_loss /= max(1, test_steps)

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Test Loss      : {test_loss:.4f}")

    # 5. Full Test Set Autoregressive Generation
    print(f"\n--- Generating Autoregressive Translations for {len(test_dataset)} Held-Out Test Samples ---")
    predictions = []
    references = []
    qualitative_samples = []

    with torch.no_grad():
        for idx in tqdm(range(len(test_dataset)), desc="Translating test split"):
            sample = test_dataset[idx]
            feats = sample["features"].unsqueeze(0).to(device)
            mask = torch.ones((1, feats.shape[1]), dtype=torch.bool, device=device)
            gold_text = sample["text"]

            pred_ids = model.translate(
                feats,
                max_length=30,
                sos_id=tokenizer.SOS_ID,
                eos_id=tokenizer.EOS_ID,
                feature_mask=mask,
            )
            pred_text = tokenizer.decode(pred_ids, remove_special_tokens=True).strip()

            predictions.append(pred_text)
            references.append(gold_text)

            if len(qualitative_samples) < 30:
                qualitative_samples.append({
                    "id": sample["id"],
                    "reference": gold_text,
                    "prediction": pred_text,
                })

    # Compute NLP Metrics
    evaluator = ContinuousTranslationEvaluator(config)
    metrics = evaluator.calculate_metrics(predictions, references)
    print("\n--- Held-Out Benchmark Metrics ---")
    print(f"BLEU-1 : {metrics.get('bleu1', 0.0):.2f}")
    print(f"BLEU-2 : {metrics.get('bleu2', 0.0):.2f}")
    print(f"BLEU-3 : {metrics.get('bleu3', 0.0):.2f}")
    print(f"BLEU-4 : {metrics.get('bleu4', 0.0):.2f}")
    print(f"ROUGE-L: {metrics.get('rougeL', 0.0):.2f}")
    print(f"chrF   : {metrics.get('chrf', 0.0):.2f}")

    # 6. Comprehensive Visual Grounding Recheck
    print("\n--- Visual Grounding Diagnostic Experiments (20 Held-Out Samples) ---")
    eval_indices = list(range(min(20, len(test_dataset))))
    grounding_results = []
    encoder_pool_reps = []

    # To test decoder logit divergence across visual perturbation:
    logit_divergences = []

    for idx in eval_indices:
        sample = test_dataset[idx]
        f_orig = sample["features"].unsqueeze(0).to(device)
        m_orig = torch.ones((1, f_orig.shape[1]), dtype=torch.bool, device=device)
        T_valid = f_orig.shape[1]

        # Shuffled
        f_shuf = f_orig.clone()
        perm = torch.randperm(T_valid)
        f_shuf[0, :T_valid] = f_orig[0, :T_valid][perm]

        # Reversed
        f_rev = f_orig.clone()
        f_rev[0, :T_valid] = torch.flip(f_orig[0, :T_valid], dims=[0])

        # Zeroed
        f_zero = torch.zeros_like(f_orig)

        # Substituted (another sample from test split)
        sub_idx = (idx + 7) % len(test_dataset)
        sub_sample = test_dataset[sub_idx]
        f_sub = sub_sample["features"].unsqueeze(0).to(device)
        m_sub = torch.ones((1, f_sub.shape[1]), dtype=torch.bool, device=device)

        with torch.no_grad():
            pred_orig_ids = model.translate(f_orig, max_length=20, feature_mask=m_orig)
            pred_shuf_ids = model.translate(f_shuf, max_length=20, feature_mask=m_orig)
            pred_rev_ids = model.translate(f_rev, max_length=20, feature_mask=m_orig)
            pred_zero_ids = model.translate(f_zero, max_length=20, feature_mask=m_orig)
            pred_sub_ids = model.translate(f_sub, max_length=20, feature_mask=m_sub)

            # Get encoder outputs and measure temporal attention distribution
            enc_out, dec_h = model.encoder(f_orig, mask=m_orig)
            valid_enc = enc_out[0, :T_valid]  # [T_valid, enc_dim]
            pool_rep = valid_enc.mean(dim=0).cpu().numpy()
            encoder_pool_reps.append(pool_rep)

            # Attention weights at step 0
            attn_weights = model.decoder.attention(dec_h, enc_out, mask=m_orig)
            attn_valid = attn_weights[0, :T_valid].cpu().numpy()
            entropy = -float(np.sum(attn_valid * np.log(attn_valid + 1e-12)))
            max_entropy = float(np.log(T_valid)) if T_valid > 1 else 1.0
            norm_entropy = float(entropy / max_entropy) if max_entropy > 0 else 1.0
            peak_pos = int(np.argmax(attn_valid))
            is_final = (peak_pos == T_valid - 1)

            # Decoder logit divergence between original and zeroed/substituted
            # Feed single step <sos> to measure token probability divergence
            sos_token = torch.tensor([tokenizer.SOS_ID], device=device)
            l_orig, _, _ = model.decoder(sos_token, dec_h, enc_out, mask=m_orig)
            prob_orig = F.softmax(l_orig, dim=-1)

            enc_sub, h_sub = model.encoder(f_sub, mask=m_sub)
            l_sub, _, _ = model.decoder(sos_token, h_sub, enc_sub, mask=m_sub)
            prob_sub = F.softmax(l_sub, dim=-1)

            # Jensen-Shannon divergence
            m_prob = 0.5 * (prob_orig + prob_sub)
            js_div = 0.5 * (F.kl_div(m_prob.log(), prob_orig, reduction="batchmean") +
                            F.kl_div(m_prob.log(), prob_sub, reduction="batchmean")).item()
            logit_divergences.append(js_div)

        p_orig_text = tokenizer.decode(pred_orig_ids, remove_special_tokens=True).strip()
        p_shuf_text = tokenizer.decode(pred_shuf_ids, remove_special_tokens=True).strip()
        p_rev_text = tokenizer.decode(pred_rev_ids, remove_special_tokens=True).strip()
        p_zero_text = tokenizer.decode(pred_zero_ids, remove_special_tokens=True).strip()
        p_sub_text = tokenizer.decode(pred_sub_ids, remove_special_tokens=True).strip()

        grounding_results.append({
            "id": sample["id"],
            "reference": sample["text"],
            "pred_original": p_orig_text,
            "pred_shuffled": p_shuf_text,
            "pred_reversed": p_rev_text,
            "pred_zeroed": p_zero_text,
            "pred_substituted": p_sub_text,
            "match_shuffled": (p_orig_text == p_shuf_text),
            "match_reversed": (p_orig_text == p_rev_text),
            "match_zeroed": (p_orig_text == p_zero_text),
            "match_substituted": (p_orig_text == p_sub_text),
            "T_valid": T_valid,
            "peak_attention_frame": peak_pos,
            "is_final_frame_sink": is_final,
            "attention_entropy_ratio": norm_entropy,
            "js_divergence_orig_vs_sub": js_div,
        })

    # Summary statistics for grounding
    shuf_match_rate = float(np.mean([r["match_shuffled"] for r in grounding_results]) * 100)
    rev_match_rate = float(np.mean([r["match_reversed"] for r in grounding_results]) * 100)
    zero_match_rate = float(np.mean([r["match_zeroed"] for r in grounding_results]) * 100)
    sub_match_rate = float(np.mean([r["match_substituted"] for r in grounding_results]) * 100)
    final_sink_rate = float(np.mean([r["is_final_frame_sink"] for r in grounding_results]) * 100)
    mean_attn_entropy = float(np.mean([r["attention_entropy_ratio"] for r in grounding_results]))
    mean_js_div = float(np.mean(logit_divergences))

    # Encoder representation variance & cosine similarity
    enc_mat = np.array(encoder_pool_reps)  # [N, enc_dim]
    t_mat = torch.tensor(enc_mat, dtype=torch.float32)
    norm_mat = F.normalize(t_mat, p=2, dim=-1)
    cos_raw = torch.mm(norm_mat, norm_mat.t()).numpy()
    mask_off = ~np.eye(len(enc_mat), dtype=bool)
    mean_cos_raw = float(cos_raw[mask_off].mean())

    # Centered cosine similarity (subtract mean representation)
    mean_vec = t_mat.mean(dim=0, keepdim=True)
    centered_mat = t_mat - mean_vec
    norm_centered = F.normalize(centered_mat, p=2, dim=-1)
    cos_centered = torch.mm(norm_centered, norm_centered.t()).numpy()
    mean_cos_centered = float(cos_centered[mask_off].mean())

    # Between-video variance vs within-video temporal variance
    between_video_var = float(enc_mat.var(axis=0).mean())

    within_vars = []
    with torch.no_grad():
        for idx in eval_indices:
            sample = test_dataset[idx]
            feats = sample["features"].unsqueeze(0).to(device)
            mask = torch.ones((1, feats.shape[1]), dtype=torch.bool, device=device)
            T_valid = feats.shape[1]
            enc_out, _ = model.encoder(feats, mask=mask)
            v_enc = enc_out[0, :T_valid].cpu().numpy()
            within_vars.append(float(v_enc.var(axis=0).mean()))
    mean_within_video_var = float(np.mean(within_vars))

    print(f"\n--- Grounding Summary Across 20 Held-Out Samples ---")
    print(f"Original == Shuffled Match Rate   : {shuf_match_rate:.1f}% (P6 Baseline: 95.0%)")
    print(f"Original == Reversed Match Rate   : {rev_match_rate:.1f}%")
    print(f"Original == Zeroed Match Rate     : {zero_match_rate:.1f}%")
    print(f"Original == Substituted Match Rate: {sub_match_rate:.1f}% (P6 Baseline: 90.0%)")
    print(f"Attention Final-Frame Sink Rate   : {final_sink_rate:.1f}% (P6 Baseline: 100.0%)")
    print(f"Mean Attention Entropy Ratio      : {mean_attn_entropy:.4f}")
    print(f"Raw Encoder Cosine Similarity     : {mean_cos_raw:.4f} (P6 Baseline: 0.9963)")
    print(f"Centered Encoder Cosine Similarity: {mean_cos_centered:.4f}")
    print(f"Between-Video Feature Variance    : {between_video_var:.6f}")
    print(f"Within-Video Temporal Variance    : {mean_within_video_var:.6f}")
    print(f"Decoder Logit JS Divergence       : {mean_js_div:.6f}")

    # Save full report
    report = {
        "metadata": {
            "checkpoint_path": str(ckpt_path),
            "tokenizer_path": str(spm_path),
            "tokenizer_type": "SentencePiece BPE",
            "vocab_size": vocab_size,
            "manifest_path": str(manifest_path),
            "total_samples": len(manifest_df),
            "splits": {"train": 4029, "dev": 522, "test": 513},
        },
        "test_evaluation": {
            "val_loss": val_loss,
            "test_loss": test_loss,
            "metrics": metrics,
            "sample_count": len(test_dataset),
        },
        "grounding_audit": {
            "shuffled_match_percent": shuf_match_rate,
            "reversed_match_percent": rev_match_rate,
            "zeroed_match_percent": zero_match_rate,
            "substituted_match_percent": sub_match_rate,
            "final_frame_sink_percent": final_sink_rate,
            "mean_attention_entropy_ratio": mean_attn_entropy,
            "raw_pairwise_cosine_similarity": mean_cos_raw,
            "centered_pairwise_cosine_similarity": mean_cos_centered,
            "between_video_variance": between_video_var,
            "within_video_temporal_variance": mean_within_video_var,
            "decoder_js_divergence_orig_vs_sub": mean_js_div,
            "samples": grounding_results,
        },
        "qualitative_examples": qualitative_samples[:25],
    }

    report_path = project_root / "logs" / "p8_validation_report.json"
    report_path.write_text(json.dumps(convert_floats(report), indent=2), encoding="utf-8")
    print(f"\n[Report] Saved complete P8 validation report to: {report_path}")
    return report


if __name__ == "__main__":
    evaluate_p8()
