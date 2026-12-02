# SignBridge AI — Master Model, Architecture & Checkpoint Status

**Audit Date:** 2026-11-23  
**Auditor:** Senior AI/ML Engineer & Systems Architect  
**Project:** SignBridge AI (Final-Year B.Tech CSE Project)  
**Strict Mode:** Checkpoint Tensor Inspection & Reproducibility Verification  

---

## 1. Verified Model Registry Overview

| Model Identifier | Target Capability | Architecture Type | Input Dimensions | Output Classes | Checkpoint Path | Trainable Parameters | Official Held-Out Benchmark |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BiLSTM-Attention (Phase 1)** | Isolated ISL Word Signs | 2-Layer BiLSTM + Bahdanau Additive Attention | `(batch, 64, 108)` | 25 Signs | `checkpoints/best.pt` | **2,530,801** | **Top-1: 93.68%**, Top-3: 98.95% (95 test videos) |
| **AlphabetMLP (Phase 2)** | Static ISL Letters & Numerals | 3-Layer MLP + LayerNorm + Residual Skip | `(batch, 128)` | 34 Classes | `checkpoints/phase2_alphabet/best_alphabet_mlp.pt` | **21,122** | **Top-1: 58.33%**, Top-3: 87.50% (Signer 6, 48 samples) |
| **DTW Dynamic Matcher** | Dynamic Letters ('J' and 'Z') | Dynamic Time Warping Trajectory Classifier | `(batch, 16, 3)` | 2 Classes ('J', 'Z') | `src/alphabet/model.py` (Templates in memory) | *Non-parametric* | **Top-1: 50.00%** (Signer 6, 2 test videos) |
| **Gloss Translator (Phase 3)** | Gloss-to-English Translation | Hybrid Heuristic Rule Engine + Groq Llama 3 | Text Gloss Tokens | English Text | `src/translation/translator.py` | *Hybrid / Cloud* | Evaluated via unit tests in `test_translation.py` |

---

## 2. Model 1: Phase 1 Isolated Word Sign Recognizer

### Architecture Specifications
- **Input Representation:** 64 temporal frames $\times$ 108 coordinate features (12 upper-body pose keypoints + 42 left hand + 42 right hand landmarks). Coordinates are centered at the neck anchor and normalized to $[-1, 1]$.
- **Layer Breakdown:**
  1. `InputNorm`: `LayerNorm(108)` (216 params).
  2. `BiLSTM Encoder`: 2 stacked bidirectional LSTM layers, `hidden_size=256`, `dropout=0.3`.
  3. `Bahdanau Attention`: Learnable query vector scoring temporal frames ($W_k, W_v, V_a$).
  4. `Classification Head`: `Linear(512, 256) -> BatchNorm1d(256) -> ReLU -> Dropout(0.4) -> Linear(256, 25)`.
- **Parameter Count Verification:**
  - **Trainable Parameters:** **2,530,801** (exact PyTorch count).
  - **Total Elements in Checkpoint:** **2,531,314** (includes 513 non-trainable BatchNorm tracking registers: `running_mean`, `running_var`, `num_batches_tracked`).
  - *Parameter Count Discrepancy Note:* Earlier documentation mentioned 2,525,209 parameters. That was a preliminary prototype without `LayerNorm(108)` (216 params) and with a smaller penultimate projection layer. The physical production weights in `best.pt` contain exactly 2,530,801 parameters.
- **Physical Checkpoint:**
  - File: `SignBridgeAI/checkpoints/best.pt` (and duplicate `bilstm_best.pt`).
  - File Size: **28.99 MB** (contains model weights, AdamW optimizer state, epoch 42 metadata, training config).

### Verified Training & Test Performance
- **Training Corpus:** AI4Bharat INCLUDE (Pilot 25 Subset: 358 train, 45 val, 95 test).
- **Optimizer:** AdamW, learning rate $1 \times 10^{-3}$, cosine annealing schedule, batch size 16.
- **Test Metrics on 95 Unseen Videos (`logs/test_evaluation_report.json`):**
  - **Top-1 Accuracy:** **93.68%** (89 out of 95 videos correct).
  - **Top-3 Accuracy:** **98.95%** (94 out of 95 in Top 3).
  - **Macro Precision:** **0.9500**.
  - **Macro Recall:** **0.9400**.
  - **Macro F1-Score:** **0.9336**.
  - **Weighted F1-Score:** **0.9343**.
- **Reproducibility Status:** Independently reproduced and verified via `test_model.py` and `test_upload_pipeline.py`.

---

## 3. Model 2: Phase 2 Static Alphabet & Numeral Recognizer (`AlphabetMLP`)

### Architecture Specifications
- **Input Representation:** 128-dimensional feature vector:
  - 84 coordinates (21 points $\times$ 2 hands $\times$ 2 coordinates $X, Y$) normalized to wrist center.
  - 10 joint angles (flexion/extension per digit).
  - 20 inter-fingertip and fingertip-to-wrist distance ratios.
  - 4 hand bounding box aspect ratio and spatial dispersion descriptors.
  - 2 hand presence/confidence mask indicators.
- **Layer Breakdown:**
  1. `FC1`: `Linear(128, 96) -> LayerNorm(96) -> ReLU -> Dropout(0.3)`.
  2. `FC2`: `Linear(96, 64) -> LayerNorm(64) -> ReLU -> Dropout(0.2)`.
  3. `Skip Connection`: `Linear(128, 64)` projection added to `FC2` output.
  4. `FC3`: `Linear(64, 34)` producing 34 static class logits.
- **Total Parameters:** **21,122** parameters (all trainable).
- **Physical Checkpoint:**
  - File: `SignBridgeAI/checkpoints/phase2_alphabet/best_alphabet_mlp.pt`.
  - File Size: **261 KB** (0.255 MB).
  - Best Validation Epoch: **Epoch 66** (best validation loss: 1.7289).

### Verified Empirical Performance (`evaluation_metrics.json`)

| Evaluation Split | Signers Present | Total Samples | Classes Evaluated | Top-1 Accuracy | Top-3 Accuracy | Macro F1 | Weighted F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train Split** | Signers 1–4 | 232 | 34 (All classes) | **85.78%** | **96.55%** | **0.7919** | **0.8379** |
| **Validation Split** | Signer 5 | 58 | 34 (All classes) | **70.69%** | **86.21%** | **0.6265** | **0.6540** |
| **Held-Out Test Split** | **Signer 6 (Strictly Unseen)** | **48** | **24 (Letters A–Y only)** | **58.33%** | **87.50%** | **0.4861** | **0.4861** |

### Critical Analytical Findings:
1. **Severe Generalization Drop on Unseen Signer:**
   - 85.78% on train $\implies$ 58.33% on held-out test.
   - The drop is driven by wrist rotation variations: Signer 6 held their hand at a slight oblique angle, shifting raw $(X, Y)$ coordinate vectors into unrepresented feature territory.
2. **Numerals are Completely Missing from Test Set:**
   - Signer 6 in the source ISLAN dataset was recorded **only for alphabets A–Z**.
   - Held-out test evaluation on numerals is **0 samples**.
3. **Digit 0 is Unsupported:**
   - Output logit 0 corresponds to cardinal number `10` (dual-handed $5+5$ fingers).
   - Single-handed digit `0` has no training samples and is explicitly rejected as unsupported.

---

## 4. Model 3: Phase 2 Dynamic Trajectory Matcher ('J' & 'Z')

- **Algorithm:** Dynamic Time Warping (DTW) distance on 16-frame 3D fingertip coordinate trajectories ($X, Y, Z$).
- **Data Availability:** Only 12 total physical videos in the entire ISLAN repository (6 for J, 6 for Z).
- **Empirical Evaluation:**
  - Validation (Signer 5): 2/2 correct (100%), confidences 0.35 on J, 0.49 on Z.
  - Held-Out Test (Signer 6): **1/2 correct (50%)**, J misclassified as Z with 0.158 confidence.
- **Status:** **EXPERIMENTAL PROTOTYPE**. Not statistically reliable due to extreme sample scarcity.

---

## 5. Perception Backbones: Google MediaPipe Tasks Vision

- `models/mediapipe/hand_landmarker.task`: Native MediaPipe binary tracking 21 3D joints per hand with handedness classification.
- `models/mediapipe/pose_landmarker_full.task`: Native MediaPipe binary tracking 33 3D skeletal body joints.
- Both files exist physically on disk and execute locally with zero cloud dependencies.
