# SignBridge AI — Milestone 5 & 6 Training & Evaluation Report

**Generated:** 2026-11-22  
**Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB VRAM, CUDA 12.4)  
**Execution Environment:** Python 3.13.17 (`SignBridgeAI/.venv`)  
**Vocabulary Scale:** Pilot 25 Isolated Indian Sign Language Classes (INCLUDE Dataset)

---

## 1. Executive Summary

The BiLSTM with Additive Temporal Attention architecture was trained on 358 augmented isolated ISL gesture sequences, validated on 45 samples, and evaluated on an independent, held-out test partition of 95 samples.

### Key Benchmark Metrics:
- **Top-1 Test Accuracy:** **93.68%** (89 / 95 samples correctly recognized)
- **Top-3 Test Accuracy:** **98.95%** (94 / 95 samples within top 3 candidates)
- **Macro Precision:** **0.95**
- **Macro Recall:** **0.94**
- **Macro F1-Score:** **0.93**
- **Peak Validation Accuracy:** **97.78%** (Achieved at Epoch 11)
- **Total Training Duration:** **9.4 seconds** across 26 epochs (Early stopping triggered)

---

## 2. Architecture Specifications

- **Input Dimension:** 64 timesteps $\times$ 108 normalized coordinates (12 upper-body pose joints + 21 left hand joints + 21 right hand joints $\times$ 2 axes, min-max scaled to $[-1, 1]$).
- **Sequence Normalization:** LayerNorm(108).
- **Recurrent Backbone:** 2-layer Bidirectional LSTM, hidden size $256$ ($512$ bidirectional outputs), dropout $0.3$.
- **Temporal Pooling:** Bahdanau-style Additive Attention mechanism producing context vector of dimension $512$ and interpretable temporal attention distributions.
- **Classification Head:** Linear(512, 256) $\rightarrow$ BatchNorm1d(256) $\rightarrow$ ReLU $\rightarrow$ Dropout(0.5) $\rightarrow$ Linear(256, 25).
- **Total Trainable Parameters:** 2,525,209.

---

## 3. Training Dynamics

- **Optimizer:** AdamW ($\text{lr} = 1\times 10^{-3}$, weight decay $= 0.01$).
- **Loss Criterion:** CrossEntropyLoss with label smoothing ($0.05$).
- **Learning Rate Schedule:** ReduceLROnPlateau ($\text{factor} = 0.5$, $\text{patience} = 5$).
- **Early Stopping:** Activated after 15 epochs without validation improvement.

### Progression Log:
| Epoch | Train Loss | Train Accuracy | Val Loss | Val Accuracy | Learning Rate | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 2.6062 | 27.9% | 2.8930 | 68.9% | 0.001000 | Best Checkpoint |
| 2 | 1.5336 | 65.1% | 1.9238 | 75.6% | 0.001000 | Best Checkpoint |
| 3 | 1.0895 | 77.9% | 0.9408 | 91.1% | 0.001000 | Best Checkpoint |
| 5 | 0.6978 | 91.6% | 0.7310 | 82.2% | 0.001000 | |
| 9 | 0.5626 | 94.1% | 0.5830 | 93.3% | 0.001000 | Best Checkpoint |
| 10 | 0.5214 | 95.3% | 0.5572 | 91.1% | 0.001000 | |
| **11** | **0.4594** | **98.3%** | **0.4567** | **97.78%** | **0.001000** | **Best Checkpoint** |
| 20 | 0.4075 | 99.7% | 0.5593 | 93.3% | 0.000500 | |
| 25 | 0.3970 | 99.7% | 0.5084 | 95.6% | 0.000250 | |

---

## 4. Per-Class Test Evaluation Breakdown (95 Held-Out Videos)

| Class ID | Sign Label | Category | Precision | Recall | F1-Score | Support |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 0 | Hello | Greetings | 1.00 | 1.00 | 1.00 | 4 |
| 1 | Thank you | Greetings | 1.00 | 1.00 | 1.00 | 4 |
| 2 | How are you | Greetings | 1.00 | 1.00 | 1.00 | 4 |
| 3 | Alright | Greetings | 1.00 | 1.00 | 1.00 | 4 |
| 4 | Good Morning | Greetings | 1.00 | 1.00 | 1.00 | 4 |
| 5 | I | Pronouns | 1.00 | 0.50 | 0.67 | 4 |
| 6 | You | Pronouns | 0.67 | 1.00 | 0.80 | 4 |
| 7 | He | Pronouns | 1.00 | 1.00 | 1.00 | 4 |
| 8 | She | Pronouns | 1.00 | 1.00 | 1.00 | 4 |
| 9 | We | Pronouns | 0.75 | 0.75 | 0.75 | 4 |
| 10 | Father | People | 1.00 | 1.00 | 1.00 | 4 |
| 11 | Mother | People | 1.00 | 1.00 | 1.00 | 4 |
| 12 | Brother | People | 1.00 | 0.50 | 0.67 | 4 |
| 13 | Sister | People | 0.67 | 1.00 | 0.80 | 4 |
| 14 | Happy | Adjectives | 1.00 | 1.00 | 1.00 | 4 |
| 15 | Good | Adjectives | 1.00 | 1.00 | 1.00 | 4 |
| 16 | Bad | Adjectives | 1.00 | 1.00 | 1.00 | 4 |
| 17 | Hot | Adjectives | 1.00 | 0.75 | 0.86 | 4 |
| 18 | Cold | Adjectives | 1.00 | 1.00 | 1.00 | 4 |
| 19 | House | Places | 1.00 | 1.00 | 1.00 | 4 |
| 20 | School | Places | 1.00 | 1.00 | 1.00 | 4 |
| 21 | Hospital | Places | 1.00 | 1.00 | 1.00 | 4 |
| 22 | Teacher | Jobs | 0.67 | 1.00 | 0.80 | 2 |
| 23 | Doctor | Jobs | 1.00 | 1.00 | 1.00 | 2 |
| 24 | Police | Jobs | 1.00 | 1.00 | 1.00 | 3 |
| **Total** | | | **0.95** | **0.94** | **0.93** | **95** |

---

## 5. Artifacts and Generated Deliverables

- **Model Weights:** [`SignBridgeAI/checkpoints/bilstm_best.pt`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/checkpoints/bilstm_best.pt)
- **Training Progression Plot:** [`SignBridgeAI/logs/training_curves.png`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/logs/training_curves.png)
- **High-Resolution Confusion Matrix:** [`SignBridgeAI/logs/confusion_matrix.png`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/logs/confusion_matrix.png)
- **Evaluation Report:** [`SignBridgeAI/logs/test_evaluation_report.json`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/logs/test_evaluation_report.json)
