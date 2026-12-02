"""SignBridge AI — Comprehensive Diagnostic Prober for Visual-to-Text Grounding Failure.

Conducts:
1. Input sensitivity experiments across 5 conditions (Original, Zeroed, Shuffled, Substituted, Reversed)
   on 20 held-out test samples.
2. Encoder representation variance and pairwise cosine similarity analysis.
3. Bahdanau attention weight distribution, entropy, and temporal dynamics analysis.
4. Step-by-step decoder probability distributions, entropy, and norm ratios (context vs hidden vs embedding).
5. Controlled diagnostic ablations (normal, zero-pose, shuffled-pose, zero-context, encoder-disabled).
"""

import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))

import json
import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig
from SignBridgeAI.src.continuous_translation.dataset import SentencePieceTokenizer
from SignBridgeAI.src.continuous_translation.model import ContinuousSignToEnglishModel


def load_model_and_tokenizer(device="cpu"):
    config = ContinuousTranslationConfig()
    spm_path = config.checkpoint_dir / "spm_bpe_5k.model"
    tokenizer = SentencePieceTokenizer(spm_path)
    
    ckpt_path = config.checkpoint_dir / "continuous_translation_best_5k.pt"
    if not ckpt_path.exists():
        ckpt_path = config.best_checkpoint_path
        
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    vocab_size = ckpt.get("vocab_size", len(tokenizer))
    
    model = ContinuousSignToEnglishModel(vocab_size=vocab_size, config=config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model, tokenizer, config, ckpt


def run_diagnostics():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GROUNDING FAILURE DIAGNOSTIC PROBE ===")
    print(f"Device: {device}")
    
    model, tokenizer, config, ckpt = load_model_and_tokenizer(device)
    manifest_path = config.dataset_dir / "manifest_5k.csv"
    if not manifest_path.exists():
        manifest_path = config.dataset_dir / "manifest_subset.csv"
        
    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].copy()
    
    # Load the exact 20 qualitative samples used previously
    qual_path = project_root / "logs" / "qualitative_predictions_5k.json"
    if qual_path.exists():
        qual_data = json.loads(qual_path.read_text(encoding="utf-8"))
        sample_ids = [q["sample_id"] for q in qual_data[:20]]
    else:
        sample_ids = test_df["id"].drop_duplicates().tolist()[:20]
        
    print(f"Loaded {len(sample_ids)} test samples for probing.")
    
    # Preload feature arrays
    samples_data = []
    for sid in sample_ids:
        row = test_df[test_df["id"] == sid].iloc[0]
        proc_path = config.processed_dir / f"{sid}.npy"
        if proc_path.exists():
            feats = np.load(proc_path)
        else:
            feats = np.zeros((30, 300), dtype=np.float32)
        samples_data.append({
            "id": sid,
            "video_ref": str(row["video_ref"]),
            "text": str(row["text"]),
            "feats": feats
        })
        
    # =========================================================================
    # EXPERIMENT 1: Input Sensitivity Tests Across 5 Conditions
    # =========================================================================
    print("\n" + "="*70)
    print("EXPERIMENT 1: INPUT SENSITIVITY TESTS (20 SAMPLES x 5 CONDITIONS)")
    print("="*70)
    
    conditions_results = []
    num_samples = len(samples_data)
    
    for i, item in enumerate(samples_data):
        sid = item["id"]
        gold = item["text"]
        feats_orig = item["feats"]
        T, D = feats_orig.shape
        
        # 1. Original
        cond_orig = feats_orig.copy()
        
        # 2. Zeroed
        cond_zero = np.zeros_like(feats_orig)
        
        # 3. Temporally Shuffled
        np.random.seed(42 + i)
        perm = np.random.permutation(T)
        cond_shuf = feats_orig[perm].copy()
        
        # 4. Substituted (next sample in list)
        next_idx = (i + 1) % num_samples
        cond_sub = samples_data[next_idx]["feats"].copy()
        
        # 5. Temporally Reversed
        cond_rev = feats_orig[::-1].copy()
        
        preds = {}
        for c_name, c_feats in [
            ("original", cond_orig),
            ("zeroed", cond_zero),
            ("shuffled", cond_shuf),
            ("substituted", cond_sub),
            ("reversed", cond_rev)
        ]:
            t_feat = torch.tensor(c_feats, dtype=torch.float32, device=device)
            pred_ids = model.translate(
                t_feat,
                max_length=40,
                sos_id=tokenizer.SOS_ID,
                eos_id=tokenizer.EOS_ID,
                repetition_penalty=1.6,
                block_consecutive_repeats=True,
            )
            preds[c_name] = tokenizer.decode(pred_ids, remove_special_tokens=True)
            
        conditions_results.append({
            "index": i + 1,
            "id": sid,
            "video_ref": item["video_ref"],
            "reference": gold,
            "original": preds["original"],
            "zeroed": preds["zeroed"],
            "shuffled": preds["shuffled"],
            "substituted": preds["substituted"],
            "reversed": preds["reversed"],
            "match_zero": preds["original"] == preds["zeroed"],
            "match_shuf": preds["original"] == preds["shuffled"],
            "match_sub": preds["original"] == preds["substituted"],
            "match_rev": preds["original"] == preds["reversed"],
        })
        
    cond_df = pd.DataFrame(conditions_results)
    
    zero_match_pct = (cond_df["match_zero"].sum() / num_samples) * 100
    shuf_match_pct = (cond_df["match_shuf"].sum() / num_samples) * 100
    sub_match_pct = (cond_df["match_sub"].sum() / num_samples) * 100
    rev_match_pct = (cond_df["match_rev"].sum() / num_samples) * 100
    
    print("\n--- Input Sensitivity Identity Percentages ---")
    print(f"Original == Zeroed Input     : {cond_df['match_zero'].sum()}/{num_samples} ({zero_match_pct:.1f}%)")
    print(f"Original == Shuffled Input   : {cond_df['match_shuf'].sum()}/{num_samples} ({shuf_match_pct:.1f}%)")
    print(f"Original == Substituted Input: {cond_df['match_sub'].sum()}/{num_samples} ({sub_match_pct:.1f}%)")
    print(f"Original == Reversed Input   : {cond_df['match_rev'].sum()}/{num_samples} ({rev_match_pct:.1f}%)")
    
    # =========================================================================
    # EXPERIMENT 2: Encoder & Attention Behavior Inspection
    # =========================================================================
    print("\n" + "="*70)
    print("EXPERIMENT 2: ENCODER REPRESENTATIONS & ATTENTION DYNAMICS")
    print("="*70)
    
    # 1. Encoder Representation Analysis
    encoder_summaries = []
    encoder_variances = []
    
    with torch.no_grad():
        for item in samples_data:
            t_feat = torch.tensor(item["feats"], dtype=torch.float32, device=device).unsqueeze(0)
            enc_out, hidden = model.encoder(t_feat) # enc_out: [1, T, 512], hidden: [1, 256]
            
            # Mean temporal representation
            mean_enc = enc_out.mean(dim=1).squeeze(0) # [512]
            var_enc = enc_out.var(dim=1).mean().item()
            
            encoder_summaries.append(mean_enc)
            encoder_variances.append(var_enc)
            
    # Pairwise Cosine Similarity between the 20 distinct videos
    enc_tensor = torch.stack(encoder_summaries, dim=0) # [20, 512]
    enc_norm = F.normalize(enc_tensor, p=2, dim=-1)
    cos_sim_matrix = torch.mm(enc_norm, enc_norm.t()).cpu().numpy()
    
    # Compute off-diagonal average similarity
    mask = ~np.eye(num_samples, dtype=bool)
    off_diag_sim = cos_sim_matrix[mask]
    avg_cosine_sim = float(np.mean(off_diag_sim))
    min_cosine_sim = float(np.min(off_diag_sim))
    max_cosine_sim = float(np.max(off_diag_sim))
    
    print("\n--- Encoder Representation Diversity ---")
    print(f"Mean temporal variance per video : {np.mean(encoder_variances):.4f}")
    print(f"Average pairwise cosine similarity: {avg_cosine_sim:.4f}")
    print(f"Cosine similarity range          : [{min_cosine_sim:.4f}, {max_cosine_sim:.4f}]")
    
    # Compare Original vs Zeroed vs Shuffled Encoder Reps
    with torch.no_grad():
        t_orig = torch.tensor(samples_data[0]["feats"], dtype=torch.float32, device=device).unsqueeze(0)
        t_zero = torch.zeros_like(t_orig)
        perm = np.random.permutation(t_orig.shape[1])
        t_shuf = t_orig[:, perm, :]
        
        enc_orig, _ = model.encoder(t_orig)
        enc_zero, _ = model.encoder(t_zero)
        enc_shuf, _ = model.encoder(t_shuf)
        
        orig_vec = F.normalize(enc_orig.mean(dim=1), dim=-1)
        zero_vec = F.normalize(enc_zero.mean(dim=1), dim=-1)
        shuf_vec = F.normalize(enc_shuf.mean(dim=1), dim=-1)
        
        sim_orig_zero = torch.cosine_similarity(orig_vec, zero_vec).item()
        sim_orig_shuf = torch.cosine_similarity(orig_vec, shuf_vec).item()
        print(f"Cosine sim (Original vs Zeroed enc): {sim_orig_zero:.4f}")
        print(f"Cosine sim (Original vs Shuf enc)  : {sim_orig_shuf:.4f}")

    # 2. Detailed Step-by-Step Attention & Decoder Probability Inspection
    print("\n--- Step-by-Step Attention & Probability Dynamics (Sample 1) ---")
    step_diagnostics = []
    with torch.no_grad():
        t_feat = torch.tensor(samples_data[0]["feats"], dtype=torch.float32, device=device).unsqueeze(0)
        enc_outputs, hidden = model.encoder(t_feat)
        T = enc_outputs.shape[1]
        token = torch.tensor([tokenizer.SOS_ID], device=device, dtype=torch.long)
        
        for step in range(1, 10):
            # Decoder step
            embedded = model.decoder.embedding(token)
            attn_weights = model.decoder.attention(hidden, enc_outputs) # [1, T]
            context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1) # [1, 512]
            rnn_input = torch.cat([embedded, context], dim=-1)
            hidden = model.decoder.rnn(rnn_input, hidden)
            out_input = torch.cat([hidden, context, embedded], dim=-1)
            logits = model.decoder.fc_out(out_input) # [1, vocab_size]
            
            # Attention stats
            attn_np = attn_weights.squeeze(0).cpu().numpy()
            entropy = -np.sum(attn_np * np.log(attn_np + 1e-12))
            uniform_entropy = math.log(T)
            norm_entropy = entropy / uniform_entropy
            peak_pos = int(np.argmax(attn_np))
            peak_val = float(np.max(attn_np))
            
            # Decoder probability stats
            probs = F.softmax(logits, dim=-1).squeeze(0)
            top5_probs, top5_ids = torch.topk(probs, 5)
            top1_id = top5_ids[0].item()
            top1_prob = top5_probs[0].item()
            top1_token = tokenizer.sp.id_to_piece(top1_id)
            
            # Norms of hidden, context, embedded
            norm_h = hidden.norm().item()
            norm_c = context.norm().item()
            norm_e = embedded.norm().item()
            
            step_record = {
                "step": step,
                "top1_token": top1_token,
                "top1_prob": round(top1_prob, 4),
                "attn_entropy_ratio": round(norm_entropy, 4),
                "attn_peak_val": round(peak_val, 4),
                "attn_peak_pos": peak_pos,
                "norm_context": round(norm_c, 3),
                "norm_hidden": round(norm_h, 3),
                "norm_embed": round(norm_e, 3),
                "top3": [(tokenizer.sp.id_to_piece(i.item()), round(p.item(), 3)) for p, i in zip(top5_probs[:3], top5_ids[:3])]
            }
            step_diagnostics.append(step_record)
            token = torch.tensor([top1_id], device=device, dtype=torch.long)
            
    for s in step_diagnostics:
        print(f"Step {s['step']}: Top='{s['top1_token']}' (p={s['top1_prob']:.2f}) | Attn Entropy Ratio: {s['attn_entropy_ratio']:.2f} (Peak={s['attn_peak_val']:.2f} at frame {s['attn_peak_pos']}) | Norms: C={s['norm_context']:.1f}, H={s['norm_hidden']:.1f}, E={s['norm_embed']:.1f} | Top3: {s['top3']}")

    # =========================================================================
    # EXPERIMENT 3: Controlled Diagnostic Ablations
    # =========================================================================
    print("\n" + "="*70)
    print("EXPERIMENT 3: CONTROLLED DIAGNOSTIC ABLATIONS")
    print("="*70)
    
    ablation_results = []
    
    with torch.no_grad():
        for i in range(min(5, len(samples_data))):
            item = samples_data[i]
            t_orig = torch.tensor(item["feats"], dtype=torch.float32, device=device).unsqueeze(0)
            
            # 1. Normal
            pred_normal = tokenizer.decode(model.translate(t_orig, max_length=30, repetition_penalty=1.6))
            
            # 2. Zero-Pose Input
            t_zero = torch.zeros_like(t_orig)
            pred_zero = tokenizer.decode(model.translate(t_zero, max_length=30, repetition_penalty=1.6))
            
            # 3. Shuffled-Pose Input
            perm = np.random.permutation(t_orig.shape[1])
            t_shuf = t_orig[:, perm, :]
            pred_shuf = tokenizer.decode(model.translate(t_shuf, max_length=30, repetition_penalty=1.6))
            
            # 4. Zero-Context Ablation (c_t forced to 0 at every decoder step)
            enc_out, hidden = model.encoder(t_orig)
            tok = torch.tensor([tokenizer.SOS_ID], device=device, dtype=torch.long)
            gen_ids_zero_c = []
            for _ in range(30):
                embedded = model.decoder.embedding(tok)
                context_zero = torch.zeros_like(enc_out[:, 0, :])
                rnn_input = torch.cat([embedded, context_zero], dim=-1)
                hidden = model.decoder.rnn(rnn_input, hidden)
                out_input = torch.cat([hidden, context_zero, embedded], dim=-1)
                logits = model.decoder.fc_out(out_input)
                # Repetition penalty
                if len(gen_ids_zero_c) > 0:
                    for prev_id in set(gen_ids_zero_c):
                        if logits[0, prev_id] > 0:
                            logits[0, prev_id] /= 1.6
                        else:
                            logits[0, prev_id] *= 1.6
                    logits[0, gen_ids_zero_c[-1]] = -1e4
                pid = logits.argmax(dim=-1).item()
                if pid == tokenizer.EOS_ID:
                    break
                gen_ids_zero_c.append(pid)
                tok = torch.tensor([pid], device=device, dtype=torch.long)
            pred_zero_c = tokenizer.decode(gen_ids_zero_c)
            
            # 5. Encoder-Disabled Baseline (Both dec_init_hidden and context forced to 0)
            hidden_zero = torch.zeros((1, model.decoder.rnn.hidden_size), device=device)
            tok = torch.tensor([tokenizer.SOS_ID], device=device, dtype=torch.long)
            gen_ids_no_enc = []
            for _ in range(30):
                embedded = model.decoder.embedding(tok)
                context_zero = torch.zeros((1, model.encoder.enc_out_dim), device=device)
                rnn_input = torch.cat([embedded, context_zero], dim=-1)
                hidden_zero = model.decoder.rnn(rnn_input, hidden_zero)
                out_input = torch.cat([hidden_zero, context_zero, embedded], dim=-1)
                logits = model.decoder.fc_out(out_input)
                if len(gen_ids_no_enc) > 0:
                    for prev_id in set(gen_ids_no_enc):
                        if logits[0, prev_id] > 0:
                            logits[0, prev_id] /= 1.6
                        else:
                            logits[0, prev_id] *= 1.6
                    logits[0, gen_ids_no_enc[-1]] = -1e4
                pid = logits.argmax(dim=-1).item()
                if pid == tokenizer.EOS_ID:
                    break
                gen_ids_no_enc.append(pid)
                tok = torch.tensor([pid], device=device, dtype=torch.long)
            pred_no_enc = tokenizer.decode(gen_ids_no_enc)
            
            ablation_results.append({
                "sample_id": item["id"],
                "reference": item["text"],
                "normal": pred_normal,
                "zero_pose": pred_zero,
                "shuffled_pose": pred_shuf,
                "zero_context_c": pred_zero_c,
                "encoder_disabled": pred_no_enc
            })

    print("\n--- Ablation Comparisons (5 Samples) ---")
    for ab in ablation_results:
        print(f"\nSample: {ab['sample_id']}")
        print(f"  Ref             : {ab['reference']}")
        print(f"  Normal          : {ab['normal']}")
        print(f"  Zero-Pose       : {ab['zero_pose']}")
        print(f"  Shuffled-Pose   : {ab['shuffled_pose']}")
        print(f"  Zero-Context    : {ab['zero_context_c']}")
        print(f"  Encoder-Disabled: {ab['encoder_disabled']}")

    # =========================================================================
    # EXPERIMENT 4: Parameter & Linear Weight Sensitivity Analysis
    # =========================================================================
    print("\n--- Linear Output Weight Analysis in fc_out ---")
    # fc_out[0] has weight [256, dec_dim + enc_dim + embed_dim] = [256, 256 + 512 + 128] = [256, 896]
    w = model.decoder.fc_out[0].weight.data
    # w: [256, 896]
    w_hidden = w[:, :256]          # [256, 256]
    w_context = w[:, 256:768]      # [256, 512]
    w_embed = w[:, 768:]           # [256, 128]
    
    print(f"Norm of W_hidden  (hidden state): {w_hidden.norm().item():.3f} (mean={w_hidden.abs().mean().item():.4f})")
    print(f"Norm of W_context (visual context): {w_context.norm().item():.3f} (mean={w_context.abs().mean().item():.4f})")
    print(f"Norm of W_embed   (token embed)  : {w_embed.norm().item():.3f} (mean={w_embed.abs().mean().item():.4f})")
    
    # Save all probing results
    report = {
        "num_samples_probed": num_samples,
        "input_sensitivity": {
            "zero_match_percent": zero_match_pct,
            "shuffled_match_percent": shuf_match_pct,
            "substituted_match_percent": sub_match_pct,
            "reversed_match_percent": rev_match_pct,
            "sample_comparisons": conditions_results
        },
        "encoder_representation": {
            "mean_temporal_variance": float(np.mean(encoder_variances)),
            "average_pairwise_cosine_similarity": avg_cosine_sim,
            "min_cosine_similarity": min_cosine_sim,
            "max_cosine_similarity": max_cosine_sim,
            "sim_original_vs_zeroed": sim_orig_zero,
            "sim_original_vs_shuffled": sim_orig_shuf
        },
        "step_diagnostics_sample1": step_diagnostics,
        "ablations": ablation_results,
        "weight_norms": {
            "w_hidden_norm": float(w_hidden.norm().item()),
            "w_context_norm": float(w_context.norm().item()),
            "w_embed_norm": float(w_embed.norm().item()),
            "w_hidden_abs_mean": float(w_hidden.abs().mean().item()),
            "w_context_abs_mean": float(w_context.abs().mean().item()),
            "w_embed_abs_mean": float(w_embed.abs().mean().item())
        }
    }
    
    def convert_floats(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_floats(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_floats(i) for i in obj]
        return obj

    report_clean = convert_floats(report)
    out_path = project_root / "logs" / "grounding_failure_probe_report.json"
    out_path.write_text(json.dumps(report_clean, indent=2), encoding="utf-8")
    print(f"\nSaved grounding diagnostic report to: {out_path}")
    
    return report


if __name__ == "__main__":
    run_diagnostics()
