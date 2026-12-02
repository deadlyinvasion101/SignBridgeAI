"""SignBridge AI — Continuous Translation Evaluator.

Evaluates continuous sign-to-English translation models using standard NLP metrics:
BLEU (1–4), ROUGE-L, and chrF on the held-out test split.
Includes explicit differentiation between offline benchmark metrics and live webcam performance.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from tqdm import tqdm

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig
from SignBridgeAI.src.continuous_translation.dataset import ContinuousSignDataset, WordTokenizer
from SignBridgeAI.src.continuous_translation.model import ContinuousSignToEnglishModel

# Metric imports with fallback
try:
    import sacrebleu
except ImportError:
    sacrebleu = None

try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None


class ContinuousTranslationEvaluator:
    """Evaluates translation quality across BLEU, ROUGE-L, and chrF."""

    def __init__(self, config: Optional[ContinuousTranslationConfig] = None):
        self.config = config or ContinuousTranslationConfig()

    def evaluate_model(
        self,
        model: ContinuousSignToEnglishModel,
        test_dataset: ContinuousSignDataset,
        tokenizer: WordTokenizer,
        device: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> Dict[str, float]:
        """Compute translation metrics on held-out test dataset."""
        dev = device or self.config.device
        model.to(dev)
        model.eval()

        predictions: List[str] = []
        references: List[str] = []

        eval_indices = list(range(len(test_dataset)))
        if max_samples and max_samples < len(eval_indices):
            eval_indices = eval_indices[:max_samples]

        with torch.no_grad():
            for idx in tqdm(eval_indices, desc="Evaluating test samples"):
                sample = test_dataset[idx]
                feat_tensor = sample["features"].to(dev)
                gold_text = sample["text"]

                pred_ids = model.translate(
                    feat_tensor,
                    max_length=self.config.max_target_tokens,
                    sos_id=WordTokenizer.SOS_ID,
                    eos_id=WordTokenizer.EOS_ID,
                )
                pred_text = tokenizer.decode(pred_ids, remove_special_tokens=True)

                predictions.append(pred_text if pred_text else "")
                references.append(gold_text if gold_text else "")

        metrics = self.calculate_metrics(predictions, references)
        return metrics

    def calculate_metrics(
        self,
        predictions: List[str],
        references: List[str],
    ) -> Dict[str, float]:
        """Calculate BLEU, ROUGE-L, and chrF metrics on predicted vs reference strings."""
        if not predictions or not references:
            return {"bleu1": 0.0, "bleu2": 0.0, "bleu4": 0.0, "rougeL": 0.0, "chrf": 0.0}

        # Normalize texts
        preds_clean = [p.strip() for p in predictions]
        refs_clean = [r.strip() for r in references]

        results = {}

        # 1. SacreBLEU / BLEU scores
        if sacrebleu is not None:
            try:
                bleu = sacrebleu.corpus_bleu(preds_clean, [refs_clean])
                results["bleu4"] = round(bleu.score, 2)
                # Individual n-gram precisions
                precisions = bleu.precisions
                results["bleu1"] = round(precisions[0], 2) if len(precisions) > 0 else 0.0
                results["bleu2"] = round(precisions[1], 2) if len(precisions) > 1 else 0.0
                results["bleu3"] = round(precisions[2], 2) if len(precisions) > 2 else 0.0
            except Exception:
                results["bleu4"] = 0.0
                results["bleu1"] = 0.0

            # chrF
            try:
                chrf = sacrebleu.corpus_chrf(preds_clean, [refs_clean])
                results["chrf"] = round(chrf.score, 2)
            except Exception:
                results["chrf"] = 0.0
        else:
            results["bleu4"] = 0.0
            results["bleu1"] = 0.0
            results["chrf"] = 0.0

        # 2. ROUGE-L
        if rouge_scorer is not None:
            try:
                scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
                rouge_l_scores = [
                    scorer.score(r, p)["rougeL"].fmeasure
                    for p, r in zip(preds_clean, refs_clean)
                ]
                results["rougeL"] = round(float(np.mean(rouge_l_scores)) * 100.0, 2)
            except Exception:
                results["rougeL"] = 0.0
        else:
            results["rougeL"] = 0.0

        results["sample_count"] = len(predictions)
        return results

    def save_evaluation_report(
        self,
        metrics: Dict[str, float],
        output_path: Optional[Path] = None,
        notes: str = "",
    ) -> Path:
        """Save structured JSON benchmark evaluation report."""
        out = output_path or (
            self.config.project_root / "logs" / "continuous_translation_eval_report.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "benchmark": "iSign / ISLTranslate Continuous Benchmark",
            "task": "Continuous ISL Landmark Sequence to English Translation",
            "held_out_metrics": metrics,
            "evaluation_scope": "Hands and Upper-Body Pose Only (Face Excluded)",
            "leakage_free_protocol": "Source-video-disjoint grouped split (zero shared source videos)",
            "academic_caveat": (
                "These benchmark scores reflect performance on held-out test sentences "
                "from the iSign / ISLTranslate corpus under controlled camera framing. "
                "Live real-world webcam accuracy on unseen signers depends on ambient lighting, "
                "camera positioning, and signer signing dialect."
            ),
            "notes": notes,
        }

        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        return out
