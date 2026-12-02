# SignBridge AI — Phase 2 Model Architecture
## Specification for ISL Manual Alphabet & Numeral Recognition Engines

**Date:** 2026-11-22  
**Role:** Principal Machine Learning Engineer & Computer Vision Architect  
**Project:** SignBridge AI  
**Milestone:** Phase 2, Step 3 — ISL Alphabet & Numeral Recognition Model Development  
**Module Package:** `SignBridgeAI/src/alphabet/`  

---

## 1. Architectural Philosophy & Capacity Sizing

In sign language recognition, training high-capacity deep neural networks (e.g., ResNet-50, large ViTs) on small landmark datasets ($N < 500$) inevitably leads to catastrophic memorization and brittle generalization.

SignBridge AI adheres to an evidence-based, regularized architecture policy:
1. **Low Parameter Capacity:** Network capacity is strictly constrained to $\sim 21\text{k}$ parameters to match the sample volume of $N = 232$ training samples across 34 classes.
2. **Presence-Mask Gated Representation:** The 2-D hand presence mask $[m_{\text{left}}, m_{\text{right}}]$ is explicitly concatenated with the 126-D landmark vector to prevent missing non-dominant hands from masquerading as coordinates at the origin $(0, 0, 0)$.
3. **Decoupled Hybrid Engine:** Static alphanumeric recognition is strictly isolated from dynamic trajectory recognition ('J' and 'Z').

```
                        Input Frame / Sequence
                                  │
         ┌────────────────────────┴────────────────────────┐
         │                                                 │
   Static Image                                      Dynamic Video
  (34 Alphanumeric)                                  (Letters J & Z)
         │                                                 │
  [126-D + 2-D Mask]                                [T × 126 Landmarks]
         │                                                 │
         ▼                                                 ▼
   AlphabetMLP                                   DynamicTrajectoryClassifier
(Regularized 2-Layer MLP)                         (Dynamic Time Warping / 1-NN)
         │                                                 │
         ▼                                                 ▼
Static Logits & Top-3 Probabilities              1-NN Alignment & Trajectory Score
 (0–9, A–I, K–Y: 34 Classes)                               (J or Z)
```

---

## 2. Static Alphanumeric Model: `AlphabetMLP`

### 2.1 Layer-by-Layer Topology

| Stage | Layer Type | Input Dim | Output Dim | Activation / Norm | Regularization | Parameter Count |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Input** | Feature + Mask Concatenation | — | 128 | — | — | 0 |
| **Block 1** | Linear Projection | 128 | 96 | ReLU | LayerNorm + Dropout ($p=0.25$) | $128 \times 96 + 96 = 12,384$ |
| **Block 2** | Bottleneck Dense | 96 | 64 | ReLU | LayerNorm + Dropout ($p=0.20$) | $96 \times 64 + 64 = 6,208$ |
| **Head** | Classification Head | 64 | 34 | Linear Logits | Softmax (Inference) | $64 \times 34 + 34 = 2,210$ |
| **Total** | **AlphabetMLP** | **128** | **34** | — | — | **21,122 Parameters** |

### 2.2 Mathematical Forward Formulation

Given a normalized landmark feature vector $x_{\text{feat}} \in \mathbb{R}^{126}$ and presence mask $m \in \{0.0, 1.0\}^2$:
$$x = [x_{\text{feat}} \,\|\, m] \in \mathbb{R}^{128}$$

The forward propagation proceeds as:
$$h_1 = \text{Dropout}_{0.25}\Big(\text{ReLU}\big(\text{LayerNorm}(W_1 x + b_1)\big)\Big)$$
$$h_2 = \text{Dropout}_{0.20}\Big(\text{ReLU}\big(\text{LayerNorm}(W_2 h_1 + b_2)\big)\Big)$$
$$z = W_3 h_2 + b_3 \in \mathbb{R}^{34}$$
$$\hat{p} = \text{Softmax}(z) \in (0, 1)^{34}$$

### 2.3 Regularization Mechanisms
* **Layer Normalization:** Applied before activations to stabilize hidden activations and reduce covariate shift across different signers.
* **Dual Dropout:** Dropout rates ($0.25$ and $0.20$) prevent co-adaptation of finger coordinate channels.
* **Label Smoothing:** Cross-entropy training with $\epsilon = 0.05$ prevents overconfident probability distributions on small training sets.
* **Weight Decay:** L2 penalty of $\lambda = 10^{-4}$ on AdamW optimizer.

---

## 3. Statistical Baseline Model: `LinearBaselineClassifier`

To establish a defensible baseline and prove the non-linear value of `AlphabetMLP`, an L2-regularized Multinomial Logistic Regression model is implemented via Scikit-Learn:
$$\min_{W, b} \frac{1}{2} \|W\|_F^2 + C \sum_{i=1}^N \mathcal{L}_{\text{CE}}(W x_i + b, y_i)$$
* Solver: L-BFGS
* Regularization Strength: $C = 1.0$
* Capacity: $128 \times 34 + 34 = 4,386$ parameters.

---

## 4. Dynamic Trajectory Engine: `DynamicTrajectoryClassifier`

Letters **J** and **Z** in Indian Sign Language are defined strictly by temporal movement trajectories. They cannot be identified from static freeze-frames without acute ambiguity.

### 4.1 Trajectory Formulation
Each video sample is represented as a variable-length sequence $S \in \mathbb{R}^{T \times 126}$ where $T \in [25, 181]$ frames.

### 4.2 Dynamic Time Warping (DTW) Metric
Given test sequence $A \in \mathbb{R}^{T_A \times 126}$ and reference template $B \in \mathbb{R}^{T_B \times 126}$:
1. **Local Cost Matrix:**
   $$C(i, j) = \|A_i - B_j\|_2 \quad \forall i \in [1, T_A], j \in [1, T_B]$$
2. **Cumulative Alignment Distance:**
   $$D(i, j) = C(i, j) + \min\big(D(i-1, j), D(i, j-1), D(i-1, j-1)\big)$$
3. **Normalized Warping Distance:**
   $$d_{\text{DTW}}(A, B) = \frac{D(T_A, T_B)}{T_A + T_B}$$
4. **Classification Rule:**
   $$\hat{y} = \arg\min_{B \in \mathcal{T}_{\text{train}}} d_{\text{DTW}}(A, B)$$
   where $\mathcal{T}_{\text{train}} = \{J_1, J_2, J_3, J_4, z_1, z_2, z_3, z_4\}$ (8 reference templates across Signers 1–4).

---

## 5. Modular Package Layout

All Phase 2 recognition code is localized inside `SignBridgeAI/src/alphabet/`:

```
SignBridgeAI/src/alphabet/
├── __init__.py               # Public API exports
├── config.py                 # Dataclasses for model, training, and DTW
├── labels.py                 # 34-static and 2-dynamic canonical mappings & aliases
├── dataset.py                # PyTorch Dataset, augmentation, and DataLoaders
├── model.py                  # AlphabetMLP and LinearBaselineClassifier
├── train.py                  # Training pipeline, checkpointing, and history logging
├── evaluate.py               # Comprehensive multi-split diagnostic evaluation
├── predict.py                # High-level inference engine for static & dynamic
└── dynamic_baseline.py       # Exact Dynamic Time Warping trajectory classifier
```

---

## 6. Protection of Phase 1 Lexical Model

* Phase 1 checkpoint `checkpoints/best.pt` remains **100% unaltered** (SHA-256: `a34dd82261ff0b1076ae03118a13a951f4de647679326113e5ec69d5193ae721`).
* Phase 2 checkpoints are saved exclusively in `checkpoints/phase2_alphabet/`.
* Phase 1 holistic 108-D BiLSTM pipeline and Phase 2 hand-centric 128-D alphanumeric pipeline operate with complete architectural decoupling.
