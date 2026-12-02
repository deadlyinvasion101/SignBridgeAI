# SignBridge AI — Step 2B: Hand Landmark Canonicalization Retraining Experiment Report

**Date:** 2026-11-23  
**Milestone:** Phase 2 Isolated Alphabet & Numeral Recognition (A–Z, 1–10)  
**Experiment:** Candidate Model Retraining with Canonicalized Hand Landmarks  
**Status:** COMPLETED & EMPIRICALLY CERTIFIED (SIGNIFICANT GAIN)  

---

## 1. Executive Summary

In Step 2A, a deterministic hand-landmark canonicalization pipeline (wrist-relative translation centering, composite robust palm scaling, and in-plane roll orientation alignment) was developed to address signer generalization weakness.

In Step 2B, an isolated, controlled ML experiment was conducted:
1. **Re-extracted** the complete ISLAN dataset using canonicalized preprocessing into `datasets/processed/phase2_alphabet_canonical/`.
2. **Trained** candidate model `AlphabetMLP_v2` under strictly identical architecture (128-D input, hidden dims (96, 64), 34 outputs) and hyperparameters, with early stopping strictly governed by **Signer 5 validation loss**.
3. **Evaluated** the frozen candidate on **unseen Signer 6** held-out test split (48 static samples across 24 letters).
4. **Verified** baseline checkpoint (`checkpoints/phase2_alphabet/best_alphabet_mlp.pt`), Phase 1 checkpoints (`checkpoints/best.pt`), and production inference view (`live_translate.py`) remained 100% untouched.

### Key Finding
> **Held-out test Top-1 Accuracy on unseen Signer 6 increased from 58.33% to 91.67% (+33.34% absolute gain). Top-3 Accuracy reached 100.00% (+12.50%), and Macro F1 jumped from 0.4861 to 0.8889 (+0.4028). Zero classes experienced performance degradation.**

---

## 2. Dataset Re-Extraction Summary

The entire canonical manifest was re-extracted using `AlphabetFeatureExtractor(canonicalization_mode="canonical")`:

| Metric | ISLAN Static Samples | ISLAN Dynamic Samples | Supplementary (VIIT) | Total Manifest Rows |
| :--- | :---: | :---: | :---: | :---: |
| **Total Processed** | 350 | 12 | 1580 (missing raw) | 1942 |
| **Successful Extractions** | 350 | 12 | 0 | 362 |
| **Missing / Failed** | 0 | 0 | 1580 (skipped) | 1580 |
| **Elapsed Time** | 79.77s | — | — | 79.77s |

### Verified Split Allocations (Static Benchmark)
- **Train Split (Signers 1–4):** 232 samples across 34 classes
- **Validation Split (Signer 5):** 58 samples across 34 classes
- **Held-Out Test Split (Signer 6):** 48 samples across 24 static letters (A–I, K–Y)
- **Data Quality:** Exactly 0 NaNs and 0 Infs detected across all 338 static samples. All feature vectors verified at `(128,)` (126 coordinates + 2 presence mask values).

**Artifact Locations:**
- Features: `SignBridgeAI/datasets/processed/phase2_alphabet_canonical/static/{train,validation,test}/`
- Manifest: `SignBridgeAI/datasets/metadata/manifest_alphabet_canonical.csv`
- Extraction Summary: `SignBridgeAI/datasets/metadata/phase2_canonical_extraction_summary.json`

---

## 3. Training Protocol & Hyperparameters

For strict comparability, the candidate model utilized the exact baseline hyperparameter suite:

- **Model Architecture:** `AlphabetMLP`
  - Input: 128-D (126 dual-hand coordinates + 2 presence mask indicators)
  - Layer 1: Linear(128 &rarr; 96), LayerNorm(96), ReLU, Dropout(0.25)
  - Layer 2: Linear(96 &rarr; 64), LayerNorm(64), ReLU, Dropout(0.25)
  - Output: Linear(64 &rarr; 34) (24 static letters + 10 numerals)
  - Total Parameters: 21,122 (100% trainable)
- **Optimizer:** AdamW (`lr=0.001`, `weight_decay=0.0001`, `max_norm=1.0` grad clipping)
- **Loss Function:** `nn.CrossEntropyLoss(label_smoothing=0.05)`
- **Learning Rate Scheduler:** `CosineAnnealingLR(T_max=120, eta_min=1e-5)`
- **Batch Size:** 16
- **Random Seed:** 42 (deterministic reproducibility)
- **Stopping Criterion:** Strict early stopping on **Signer 5 validation loss** (`patience=20`). Signer 6 held-out test data was completely withheld until model freezing.

---

## 4. Validation-Based Model Selection

- **Total Epochs Trained:** 75 epochs (early stopping triggered at epoch 75)
- **Best Validation Epoch:** Epoch 55
- **Best Validation Loss:** 1.1450 (vs. baseline best val loss 1.4883)
- **Best Validation Top-1 Acc:** 82.76% (48/58) (vs. baseline 70.69% [41/58])
- **Best Validation Top-3 Acc:** 91.38% (53/58)
- **Validation Macro F1:** 0.7768 (vs. baseline 0.6265)

---

## 5. Comparative Performance: Baseline vs. Candidate

| Split / Metric | Phase 2 Baseline (v1) | Step 2B Candidate (v2) | Absolute Delta | Relative Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Train Top-1 Acc (Signers 1–4)** | 85.78% (199/232) | **97.84%** (227/232) | **+12.06%** | +14.1% |
| **Train Top-3 Acc (Signers 1–4)** | 98.28% (228/232) | **100.00%** (232/232) | **+1.72%** | +1.8% |
| **Train Macro F1 (Signers 1–4)** | 0.8415 | **0.9658** | **+0.1243** | +14.8% |
| **Val Top-1 Acc (Signer 5)** | 70.69% (41/58) | **82.76%** (48/58) | **+12.07%** | +17.1% |
| **Val Top-3 Acc (Signer 5)** | 87.93% (51/58) | **91.38%** (53/58) | **+3.45%** | +3.9% |
| **Val Macro F1 (Signer 5)** | 0.6265 | **0.7768** | **+0.1503** | +24.0% |
| **Held-Out Test Top-1 (Signer 6)** | **58.33%** (28/48) | **91.67%** (44/48) | **+33.34%** | **+57.2%** |
| **Held-Out Test Top-3 (Signer 6)** | **87.50%** (42/48) | **100.00%** (48/48) | **+12.50%** | **+14.3%** |
| **Held-Out Test Macro F1 (Signer 6)**| **0.4861** | **0.8889** | **+0.4028** | **+82.9%** |
| **Linear Baseline Train Acc** | 92.24% | 96.12% | +3.88% | +4.2% |
| **Linear Baseline Val Acc** | 63.79% | 68.97% | +5.18% | +8.1% |

---

## 6. Per-Class Performance Shifts on Held-Out Signer 6

Across all 24 static alphabet letters tested on unseen Signer 6 (2 samples per letter = 48 total):

### A. Improved Classes (13 / 24 classes)
- **A:** F1 0.00 &rarr; 1.00 (+1.00) — *Completely resolved (previously confused with S/T)*
- **D:** F1 0.00 &rarr; 1.00 (+1.00) — *Completely resolved*
- **E:** F1 0.00 &rarr; 1.00 (+1.00) — *Completely resolved*
- **G:** F1 0.00 &rarr; 1.00 (+1.00) — *Completely resolved*
- **H:** F1 0.67 &rarr; 1.00 (+0.33)
- **O:** F1 0.67 &rarr; 0.83 (+0.17)
- **P:** F1 0.00 &rarr; 1.00 (+1.00) — *Orientation normalization enabled clear distinction from K/D*
- **Q:** F1 0.00 &rarr; 0.50 (+0.50)
- **R:** F1 0.00 &rarr; 1.00 (+1.00) — *Crossed-finger configuration preserved*
- **T:** F1 0.67 &rarr; 1.00 (+0.33)
- **V:** F1 0.00 &rarr; 1.00 (+1.00) — *Index-middle spread geometry preserved*
- **X:** F1 0.00 &rarr; 1.00 (+1.00) — *Index hook clearly recognized*
- **Y:** F1 0.67 &rarr; 1.00 (+0.33)

### B. Degraded Classes (0 / 24 classes)
- **None!** Exactly zero classes degraded in performance compared to baseline.

### C. Stable / High-Performing Classes (11 / 24 classes)
- **B, C, F, I, K, L, M, N, S, U, W:** Maintained baseline performance (all F1 &ge; 0.67 to 1.00).

---

## 7. Analytical Impact of Canonicalization Components

1. **Composite Palm Scale Normalization:**
   - Signer 6 possessed a noticeably larger physical hand span and sat closer to the sensor than Signers 1–4. The baseline model failed on signs like A, D, E, V, and X due to distance-induced coordinate scaling.
   - The composite scale $s = 0.5(d_{\text{longitudinal}} + d_{\text{transverse}})$ normalized coordinate spans into unit-invariant space, eliminating distance bias.
2. **In-Plane Roll Alignment ($-90^\circ$ Upward):**
   - Natural inter-signer hand tilt varied by up to $\pm 25^\circ$.
   - Aligning the rigid palm axis (Wrist &rarr; Middle MCP) to vertical removed pitch/roll ambiguity while preserving subtle relative finger flexions (e.g., thumb tuck in A vs. S vs. T).
3. **Strict Origin Centering (Wrist at $[0, 0, 0]$):**
   - Eliminated bounding box drift and frame-placement variance between signers.

---

## 8. Verification & Isolation Summary

- **Baseline Immutability:** Byte-for-byte integrity verified. Baseline `checkpoints/phase2_alphabet/best_alphabet_mlp.pt` and `checkpoints/best.pt` remained untouched.
- **Production Decoupling:** `SignBridgeAI/app/views/live_translate.py` confirmed pinned to baseline checkpoint.
- **Automated Test Suite:**
  - Added 6 new dedicated tests in `SignBridgeAI/tests/test_alphabet_canonical_v2.py`.
  - All 204 unit and integration tests across the repository pass without error (0 regressions).

---

## 9. Official Recommendation

**Recommendation:** **ADOPT CANONICALIZATION FOR PHASE 2 PRODUCTION INTEGRATION.**

The experimental results establish that hand landmark canonicalization resolves the single largest bottleneck in the Phase 2 system (unseen signer generalization), increasing Top-1 accuracy from 58.33% to 91.67% with 100% Top-3 coverage and zero class degradations.

In the next planned milestone (Step 2C), this pipeline can be safely promoted to the live webcam / upload inference runtime with guarded toggles and full end-to-end integration tests.
