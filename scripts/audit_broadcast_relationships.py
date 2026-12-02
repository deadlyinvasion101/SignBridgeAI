"""SignBridge AI — P11: Broadcast-Level Relationship & Caption Semantic Audit.

Audits the 5,064-sample continuous ISL dataset:
1. Number of clips per source broadcast video (distribution, percentiles).
2. Semantic similarity of captions within the same broadcast vs across broadcasts.
3. Duplicate and near-duplicate English references.
4. Consecutive clip semantic relationships and narrative continuity.
5. Analysis of sentence boundaries, punctuation, and fragment rates.
"""

import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

project_root = Path(__file__).resolve().parent.parent
manifest_path = project_root / "datasets" / "continuous_isl" / "manifest_5k.csv"
emb_dir = project_root / "datasets" / "continuous_isl" / "text_embeddings"


def audit_broadcasts():
    print(f"=== SIGNBRIDGE AI — BROADCAST-LEVEL RELATIONSHIP AUDIT ===")
    df = pd.read_csv(manifest_path)
    print(f"Loaded manifest with {len(df)} samples across splits.")

    # 1. Distribution of clips per source video
    vref_counts = df["video_ref"].value_counts()
    print(f"\n--- 1. Clips per Source Video Distribution (N={len(vref_counts)} source videos) ---")
    print(f"Mean clips per broadcast  : {vref_counts.mean():.2f}")
    print(f"Std dev                   : {vref_counts.std():.2f}")
    print(f"Median clips per broadcast: {vref_counts.median():.1f}")
    print(f"Min clips per broadcast   : {vref_counts.min()}")
    print(f"Max clips per broadcast   : {vref_counts.max()}")
    print(f"25th percentile           : {np.percentile(vref_counts, 25):.1f}")
    print(f"75th percentile           : {np.percentile(vref_counts, 75):.1f}")
    print(f"90th percentile           : {np.percentile(vref_counts, 90):.1f}")

    # Top broadcasts by clip count
    print("\nTop 5 Source Videos by Clip Count:")
    for vref, cnt in vref_counts.head(5).items():
        print(f"  {vref:<20}: {cnt} clips")

    # 2. Duplicate & Near-Duplicate Captions
    # Clean texts
    texts = df["text"].fillna("").astype(str).str.strip().tolist()
    text_counts = pd.Series(texts).value_counts()
    exact_duplicates = text_counts[text_counts > 1]
    print(f"\n--- 2. Duplicate English Captions ---")
    print(f"Total Unique Captions     : {len(text_counts)} / {len(df)} ({len(text_counts)/len(df)*100:.1f}%)")
    print(f"Duplicate Caption Strings : {len(exact_duplicates)} distinct strings appearing {exact_duplicates.sum()} times")
    print(f"Top Duplicate Captions:")
    for t, c in exact_duplicates.head(5).items():
        print(f"  [{c}x] \"{t[:70]}...\"" if len(t) > 70 else f"  [{c}x] \"{t}\"")

    # 3. Sentence Boundary & Fragment Analysis
    # Check if captions end with standard sentence punctuation (. ? !)
    ends_punct = [bool(re.search(r"[.?!]$", t.strip())) for t in texts]
    starts_lower = [bool(re.match(r"^[a-z]", t.strip())) for t in texts]
    starts_conjunction = [bool(re.match(r"^(and|but|or|so|because|however|as|that)\b", t.strip().lower())) for t in texts]

    print(f"\n--- 3. Sentence Boundary & Narrative Continuity Analysis ---")
    print(f"Captions ending with valid punctuation (.?!): {np.mean(ends_punct)*100:.1f}%")
    print(f"Captions starting with lowercase letter      : {np.mean(starts_lower)*100:.1f}%")
    print(f"Captions starting with conjunction (and/but/as): {np.mean(starts_conjunction)*100:.1f}%")

    # 4. Intra-Broadcast vs Inter-Broadcast Semantic Similarity
    # Load cached embeddings for test split (and train split sample)
    print(f"\n--- 4. Semantic Similarity: Intra-Broadcast vs Inter-Broadcast ---")
    test_emb_path = emb_dir / "test_embeddings.pt"
    test_emb_data = torch.load(test_emb_path, map_location="cpu", weights_only=False)
    T_test = test_emb_data["embeddings"]  # [513, 384]
    vrefs_test = test_emb_data["video_refs"]
    texts_test = test_emb_data["texts"]
    N_test = len(T_test)

    # Cosine similarity matrix
    sim_mat = torch.mm(T_test, T_test.t()).numpy()

    intra_sims = []
    consecutive_sims = []
    inter_sims = []

    for i in range(N_test):
        for j in range(i + 1, N_test):
            s = float(sim_mat[i, j])
            if vrefs_test[i] == vrefs_test[j]:
                intra_sims.append(s)
                # Check if consecutive clip in the same broadcast (e.g. suffix --1 and --2)
                id_i = test_emb_data["ids"][i]
                id_j = test_emb_data["ids"][j]
                m_i = re.search(r"--(\d+)$", id_i)
                m_j = re.search(r"--(\d+)$", id_j)
                if m_i and m_j and abs(int(m_i.group(1)) - int(m_j.group(1))) == 1:
                    consecutive_sims.append(s)
            else:
                inter_sims.append(s)

    intra_sims = np.array(intra_sims)
    consecutive_sims = np.array(consecutive_sims)
    inter_sims = np.array(inter_sims)

    print(f"Test Split Intra-Broadcast Pairs       : {len(intra_sims)}")
    print(f"  Mean Cosine Similarity               : {intra_sims.mean():.4f} (std={intra_sims.std():.4f})")
    print(f"  Pairs with Similarity > 0.40         : {np.mean(intra_sims > 0.40)*100:.1f}%")
    print(f"  Pairs with Similarity > 0.60         : {np.mean(intra_sims > 0.60)*100:.1f}%")

    print(f"\nConsecutive Clip Pairs (Same Broadcast): {len(consecutive_sims)}")
    print(f"  Mean Cosine Similarity               : {consecutive_sims.mean():.4f} (std={consecutive_sims.std():.4f})")
    print(f"  Pairs with Similarity > 0.40         : {np.mean(consecutive_sims > 0.40)*100:.1f}%")

    print(f"\nInter-Broadcast Pairs (Different Videos): {len(inter_sims)}")
    print(f"  Mean Cosine Similarity               : {inter_sims.mean():.4f} (std={inter_sims.std():.4f})")
    print(f"  Pairs with Similarity > 0.40         : {np.mean(inter_sims > 0.40)*100:.1f}%")

    # Ratio
    print(f"\nRatio Intra / Inter Mean Similarity   : {intra_sims.mean() / inter_sims.mean():.2f}x")

    # 5. Representative Narrative Sequences from a Broadcast
    print(f"\n--- 5. Representative Co-Broadcast Narrative Example (video_ref: tkPz3tmPzsY) ---")
    sub_ex = df[df["video_ref"] == "tkPz3tmPzsY"].sort_values("id").head(8)
    for _, r in sub_ex.iterrows():
        print(f"  [{r['id']}]: \"{r['text']}\"")

    results = {
        "clips_per_broadcast": {
            "mean": float(vref_counts.mean()),
            "std": float(vref_counts.std()),
            "median": float(vref_counts.median()),
            "min": int(vref_counts.min()),
            "max": int(vref_counts.max()),
            "p25": float(np.percentile(vref_counts, 25)),
            "p75": float(np.percentile(vref_counts, 75)),
            "p90": float(np.percentile(vref_counts, 90)),
        },
        "caption_duplicates": {
            "total_samples": len(df),
            "unique_captions": len(text_counts),
            "duplicate_strings_count": len(exact_duplicates),
            "duplicate_samples_count": int(exact_duplicates.sum()),
        },
        "sentence_continuity": {
            "ends_punctuation_pct": float(np.mean(ends_punct) * 100),
            "starts_lowercase_pct": float(np.mean(starts_lower) * 100),
            "starts_conjunction_pct": float(np.mean(starts_conjunction) * 100),
        },
        "similarity_comparison": {
            "intra_broadcast_mean": float(intra_sims.mean()),
            "intra_broadcast_std": float(intra_sims.std()),
            "consecutive_clip_mean": float(consecutive_sims.mean()),
            "inter_broadcast_mean": float(inter_sims.mean()),
            "inter_broadcast_std": float(inter_sims.std()),
            "ratio_intra_over_inter": float(intra_sims.mean() / inter_sims.mean()),
            "intra_over_0_40_pct": float(np.mean(intra_sims > 0.40) * 100),
            "intra_over_0_60_pct": float(np.mean(intra_sims > 0.60) * 100),
            "inter_over_0_40_pct": float(np.mean(inter_sims > 0.40) * 100),
        }
    }

    out_path = project_root / "logs" / "broadcast_relationship_audit.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved audit summary to: {out_path}")
    return results


if __name__ == "__main__":
    audit_broadcasts()
