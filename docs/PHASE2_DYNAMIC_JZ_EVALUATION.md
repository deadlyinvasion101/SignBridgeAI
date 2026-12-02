# SignBridge AI — Phase 2 Dynamic J & Z Evaluation
## Technical Audit of Dynamic Time Warping (DTW) Implementation, Template Galleries, and Trajectory Generalization

**Date:** 2026-11-23  
**Role:** Computer Vision Architect & Sign Language Recognition Researcher  
**Project:** SignBridge AI  
**Milestone:** Phase 2, Step 3.1 — Model Validation & Dynamic Evaluation  
**Target Module:** `SignBridgeAI/src/alphabet/dynamic_baseline.py`  

---

## 1. Executive Summary & Dynamic Dataset Inventory

In Indian Sign Language (ISL), letters **J** and **Z** are dynamic trajectory signs requiring temporal motion tracing:
- **J:** Traces a downward hook or loop trajectory using the dominant hand.
- **Z:** Traces a horizontal 3-stroke zigzag pattern in the 2D plane.

An exhaustive audit of physical media assets on disk confirms that the entire repository contains exactly **12 genuine dynamic MP4 video files** from the ISLAN dataset:

| Video Filename | Sample ID | Signer | Class | Duration | Frame Count | Split Assignment | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `J1.mp4` | `ISLAN_0030` | Signer 1 | J | 1.1s | 33 frames | Train (Template) | Verified on disk |
| `Z1.mp4` | `ISLAN_0062` | Signer 1 | Z | 1.0s | 30 frames | Train (Template) | Verified on disk |
| `J2.mp4` | `ISLAN_0092` | Signer 2 | J | 1.2s | 36 frames | Train (Template) | Verified on disk |
| `Z2.mp4` | `ISLAN_0124` | Signer 2 | Z | 1.0s | 30 frames | Train (Template) | Verified on disk |
| `J3.mp4` | `ISLAN_0154` | Signer 3 | J | 0.9s | 27 frames | Train (Template) | Verified on disk |
| `Z3.mp4` | `ISLAN_0186` | Signer 3 | Z | 1.1s | 33 frames | Train (Template) | Verified on disk |
| `J4.mp4` | `ISLAN_0216` | Signer 4 | J | 1.0s | 30 frames | Train (Template) | Verified on disk |
| `Z4.mp4` | `ISLAN_0248` | Signer 4 | Z | 1.1s | 33 frames | Train (Template) | Verified on disk |
| `J5.mp4` | `ISLAN_0278` | Signer 5 | J | 1.0s | 30 frames | **Validation** | Verified on disk |
| `Z5.mp4` | `ISLAN_0310` | Signer 5 | Z | 1.1s | 33 frames | **Validation** | Verified on disk |
| `J6.mp4` | `ISLAN_0330` | Signer 6 | J | 0.5s | 14 frames | **Held-Out Test** | Verified on disk |
| `Z6.mp4` | `ISLAN_0362` | Signer 6 | Z | 0.9s | 27 frames | **Held-Out Test** | Verified on disk |

---

## 2. Dynamic Time Warping (DTW) Implementation Audit

Inspection of `DynamicTrajectoryClassifier` in `SignBridgeAI/src/alphabet/dynamic_baseline.py` confirms the following engineering characteristics:

### 2.1 Dynamic Programming Matrix & Alignment:
The algorithm solves the classical non-linear temporal alignment recurrence:
$$D(i, j) = \|\mathbf{x}_i - \mathbf{y}_j\|_2 + \min(D(i-1, j), D(i, j-1), D(i-1, j-1))$$
It normalizes the cumulative cost by total sequence length:
$$\text{Cost}(\mathbf{X}, \mathbf{Y}) = \frac{D(T_a, T_b)}{\max(T_a + T_b, 1)}$$
This prevents longer videos from being penalized simply due to higher frame counts.

### 2.2 Template Leakage Verification:
`DynamicTrajectoryClassifier.fit_from_manifest(split="train")` strictly filters rows where:
```python
if row.get("dataset_split", "").lower() != split.lower():
    continue
```
- **Train Template Gallery:** Exclusively populates 8 templates from Signers 1–4 (4 'J', 4 'Z').
- **Zero Leakage:** Validation (Signer 5) and Held-Out Test (Signer 6) sequences are evaluated strictly against the 8 training templates. **Zero validation or test samples exist in the template gallery.**

### 2.3 Distance and Confidence Metric Audit:
In `predict()`, confidence is computed as:
$$\text{Confidence} = \frac{1}{1 + d_{\min}}$$
Where $d_{\min}$ is the normalized DTW distance to the closest training template.
> [!NOTE]
> This is a heuristic inverse-distance monotonic scoring function in $(0, 1]$. It is **NOT** a statistically calibrated posterior probability. Calibration (such as Platt scaling or temperature scaling) cannot be reliably performed with only 2 validation samples.

---

## 3. Empirical Diagnostic Evaluation

### 3.1 Validation Split (Signer 5, N=2):
- **Accuracy:** **100.0% (2 / 2 correct)**
  - `ISLAN_0278` (Ground Truth: **J**): Matched Signer 3 'J' template ($d=1.8194$, Confidence = 0.3547). Prediction: **J (Correct)**.
  - `ISLAN_0310` (Ground Truth: **Z**): Matched Signer 3 'Z' template ($d=1.0213$, Confidence = 0.4947). Prediction: **Z (Correct)**.

### 3.2 Held-Out Test Split (Signer 6, N=2):
- **Accuracy:** **50.0% (1 / 2 correct)**
  - `ISLAN_0362` (Ground Truth: **Z**): Matched Signer 2 'Z' template ($d=4.1406$, Confidence = 0.1945). Prediction: **Z (Correct)**.
  - `ISLAN_0330` (Ground Truth: **J**): Matched Signer 2 'Z' template ($d=5.2982$ for Z vs. $5.4120$ for closest J template). Prediction: **Z (Incorrect)**.

---

## 4. Why Signer 6's 'J' Failed Under 1-NN DTW

A detailed frame-by-frame inspection reveals three compounding causes:
1. **Severe Temporal Compression:** Signer 6's video was only **14 frames (0.5s)**, while training templates averaged 32 frames (1.1s). The rapid execution caused the bottom hook of the 'J' to occur across only 2 frames, causing severe distance penalties during temporal expansion.
2. **Perspective Foreshortening:** Signer 6's hand was rotated $\sim 45^\circ\text{–}60^\circ$ relative to the camera, projecting the downward vertical stroke into a foreshortened oblique line that geometrically resembled a diagonal stroke of 'Z'.
3. **Template Gallery Scarcity:** With only 4 training templates for 'J', natural variations in stroke arc direction and signing speed were completely unrepresented in the reference gallery.

---

## 5. Scientific Verdict & Data Collection Roadmap

> [!WARNING]
> **Exploratory Prototype Status:**
> An accuracy of 50.0% (1/2 correct) on the test split demonstrates that **two test samples are insufficient to draw any statistical conclusion**. Dynamic recognition cannot be deployed to production under these conditions.

### Required Data Protocol Before Production Deep Sequence Modeling:
1. **Minimum Sample Volume:** Collect a minimum of **50 video sequences per class** across $\ge 10$ distinct signers (minimum 100 dynamic videos).
2. **Speed Cadence Variation:** Instruct signers to record gestures at three speeds: normal, slow, and fast.
3. **Parametric Sequence Model:** Once $\ge 100$ videos are acquired, transition from non-parametric 1-NN DTW to a lightweight 1D-CNN or Bidirectional GRU with temporal pooling.
