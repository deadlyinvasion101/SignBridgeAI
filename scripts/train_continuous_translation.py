"""SignBridge AI — Continuous Translation Pipeline Execution Script.

Downloads an initial curated subset of iSign / ISLTranslate, pre-extracts
upper-body + hand features (excluding face), trains the sequence-to-sequence model,
and outputs full benchmark test evaluation metrics.
"""

import argparse
from pathlib import Path
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))

from SignBridgeAI.src.continuous_translation import (
    ContinuousISLDownloader,
    ContinuousTranslationConfig,
    ContinuousTranslationTrainer,
    ContinuousSignTranslator,
)


def main():
    parser = argparse.ArgumentParser(description="Train Continuous ISL Translation Model")
    parser.add_argument("--max_samples", type=int, default=400, help="Number of samples to download & train on")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--storage_budget_gb", type=float, default=25.0, help="Max storage budget in GB")
    args = parser.parse_args()

    print("=" * 70)
    print("SignBridge AI — Continuous ISL-to-English Translation Pipeline")
    print("=" * 70)

    config = ContinuousTranslationConfig()
    config.storage_budget_gb = args.storage_budget_gb

    # Step 1: Controlled Download
    print("\n[Step 1/4] Running Controlled Downloader...")
    downloader = ContinuousISLDownloader(config)
    subset_df = downloader.download_subset(
        max_samples=args.max_samples,
        storage_budget_gb=args.storage_budget_gb,
        max_workers=12,
    )

    # Step 2: Training
    print("\n[Step 2/4] Initializing Training Engine on RTX 4050 GPU / CUDA...")
    trainer = ContinuousTranslationTrainer(config)
    model, tokenizer, test_metrics = trainer.train(
        manifest_df=subset_df,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )

    # Step 3: Inference Smoke Test
    print("\n[Step 3/4] Running Inference Smoke Test...")
    translator = ContinuousSignTranslator(config=config)
    if translator.is_loaded:
        # Pick one test sample
        test_samples = subset_df[subset_df["split"] == "test"]
        if len(test_samples) > 0:
            sample = test_samples.iloc[0]
            sid = sample["id"]
            pose_path = config.poses_dir / f"{sid}.pose"
            pred_text = translator.translate_pose_file(pose_path)
            gold_text = sample["text"]
            print(f"Sample ID : {sid}")
            print(f"Reference : {gold_text}")
            print(f"Predicted : {pred_text}")

    print("\n[Step 4/4] Pipeline Complete!")
    print(f"Final Test Evaluation Metrics: {test_metrics}")


if __name__ == "__main__":
    main()
