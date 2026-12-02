"""SignBridge AI — Precompute & Cache English Sentence Embeddings with all-MiniLM-L6-v2.

Strictly preserves split boundaries:
- Train embeddings (4,029 samples)
- Dev embeddings (522 samples)
- Test embeddings (513 samples)
Guarantees validation and test sentences are never leaked into training.
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import torch

project_root = Path(__file__).resolve().parent.parent
manifest_path = project_root / "datasets" / "continuous_isl" / "manifest_5k.csv"
output_dir = project_root / "datasets" / "continuous_isl" / "text_embeddings"
output_dir.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def precompute_embeddings():
    print(f"=== SIGNBRIDGE AI — PRECOMPUTE TEXT EMBEDDINGS ===")
    print(f"Loading manifest from: {manifest_path}")
    df = pd.read_csv(manifest_path)
    print(f"Total samples in manifest: {len(df)}")
    print(df["split"].value_counts())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading text encoder: {MODEL_NAME} on {device}...")
    model = SentenceTransformer(MODEL_NAME, device=device)

    metadata = {
        "model_name": MODEL_NAME,
        "embedding_dim": 384,
        "normalized": True,
        "splits": {},
    }

    for split in ["train", "dev", "test"]:
        sub_df = df[df["split"] == split].copy().reset_index(drop=True)
        print(f"\nProcessing '{split}' split ({len(sub_df)} samples)...")

        texts = [str(t) if pd.notna(t) else "" for t in sub_df["text"]]
        ids = sub_df["id"].tolist()
        video_refs = sub_df["video_ref"].tolist()

        # Generate normalized 384-D sentence embeddings
        embeddings = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_tensor=True,
            device=device,
        ).cpu()

        out_data = {
            "ids": ids,
            "texts": texts,
            "video_refs": video_refs,
            "embeddings": embeddings,  # [N, 384]
        }

        out_file = output_dir / f"{split}_embeddings.pt"
        torch.save(out_data, out_file)
        print(f"Saved {split} embeddings to {out_file}: shape {embeddings.shape}")

        metadata["splits"][split] = {
            "count": len(sub_df),
            "output_file": str(out_file),
            "shape": list(embeddings.shape),
            "mean_norm": float((embeddings**2).sum(dim=-1).mean().item()),
        }

    meta_file = output_dir / "text_embeddings_metadata.json"
    meta_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved metadata to: {meta_file}")
    print("Precomputation successfully completed!")


if __name__ == "__main__":
    precompute_embeddings()
