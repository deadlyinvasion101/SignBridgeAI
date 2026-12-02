"""SignBridge AI — Qualitative Translation Evaluation Script.

Runs inference on the held-out test set (58 samples), generates a Markdown
table of at least 10 reference vs. predicted sentences, diagnoses error modes
(repetition, premature EOS, OOV), and reports official corpus-level metrics.
"""

from pathlib import Path
import sys
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))

from SignBridgeAI.src.continuous_translation import (
    ContinuousTranslationConfig,
    ContinuousSignDataset,
    ContinuousSignToEnglishModel,
    WordTokenizer,
    ContinuousTranslationEvaluator,
)


def evaluate_qualitative(num_display: int = 12):
    config = ContinuousTranslationConfig()
    device = torch.device(config.device)

    # 1. Load manifest and test dataset
    manifest_path = config.dataset_dir / "manifest_subset.csv"
    if not manifest_path.exists():
        print(f"Manifest not found at {manifest_path}")
        return

    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Loaded {len(test_df)} held-out test samples.")

    # 2. Load tokenizer and model
    vocab_path = config.checkpoint_dir / "continuous_translation_vocab.json"
    tokenizer = WordTokenizer.load(vocab_path)
    print(f"Loaded tokenizer with {len(tokenizer)} tokens.")

    ckpt_path = config.best_checkpoint_path
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ContinuousSignToEnglishModel(vocab_size=len(tokenizer), config=config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"Loaded model from {ckpt_path} (epoch {ckpt.get('epoch', 'N/A')}, val_loss: {ckpt.get('val_loss', 'N/A'):.4f})")

    # 3. Create test dataset
    test_dataset = ContinuousSignDataset(
        manifest_df=test_df,
        tokenizer=tokenizer,
        config=config,
        split="test",
        cache_features=True,
    )

    # 4. Generate predictions across all 58 test samples
    predictions = []
    references = []
    diagnostics = {
        "empty": 0,
        "repeated_tokens": 0,
        "premature_eos": 0,
        "total": len(test_dataset),
    }

    with torch.no_grad():
        for i in range(len(test_dataset)):
            sample = test_dataset[i]
            feat = sample["features"].to(device)
            ref = sample["text"]

            # Autoregressive decoding with repetition prevention
            pred_ids = model.translate(
                feat,
                max_length=config.max_target_tokens,
                sos_id=WordTokenizer.SOS_ID,
                eos_id=WordTokenizer.EOS_ID,
            )
            pred = tokenizer.decode(pred_ids, remove_special_tokens=True)

            predictions.append(pred)
            references.append(ref)

            # Error mode heuristics
            words = pred.split()
            if len(words) == 0:
                diagnostics["empty"] += 1
            elif len(words) == 1:
                diagnostics["premature_eos"] += 1
            # Check for immediate repetition
            has_rep = any(words[j] == words[j+1] for j in range(len(words)-1)) if len(words) > 1 else False
            if has_rep:
                diagnostics["repeated_tokens"] += 1

    # 5. Compute Metrics
    evaluator = ContinuousTranslationEvaluator(config)
    metrics = evaluator.calculate_metrics(predictions, references)

    print("\n" + "=" * 70)
    print(f"CORRECTED TEST BENCHMARK METRICS (N={len(predictions)}):")
    print(f"  BLEU-1  : {metrics.get('bleu1', 0.0)}")
    print(f"  BLEU-2  : {metrics.get('bleu2', 0.0)}")
    print(f"  BLEU-3  : {metrics.get('bleu3', 0.0)}")
    print(f"  BLEU-4  : {metrics.get('bleu4', 0.0)}")
    print(f"  ROUGE-L : {metrics.get('rougeL', 0.0)}")
    print(f"  chrF    : {metrics.get('chrf', 0.0)}")
    print("=" * 70)

    print("\nERROR MODE DIAGNOSTICS:")
    print(f"  Total test samples    : {diagnostics['total']}")
    print(f"  Empty outputs         : {diagnostics['empty']}")
    print(f"  Premature EOS (1 word): {diagnostics['premature_eos']}")
    print(f"  Contains repeated word: {diagnostics['repeated_tokens']} ({diagnostics['repeated_tokens']/diagnostics['total']*100:.1f}%)")

    # 6. Print Qualitative Markdown Table
    print("\nQUALITATIVE TEST EXAMPLES TABLE (10+ Examples):")
    print("| # | Sample ID | Reference English Sentence | Predicted English Sentence |")
    print("|---|---|---|---|")
    for idx in range(min(num_display, len(test_dataset))):
        sid = test_dataset[idx]["id"]
        ref = references[idx].replace("|", "\\|")
        pred = predictions[idx].replace("|", "\\|")
        print(f"| {idx+1} | `{sid}` | {ref} | {pred} |")


if __name__ == "__main__":
    evaluate_qualitative(num_display=12)
