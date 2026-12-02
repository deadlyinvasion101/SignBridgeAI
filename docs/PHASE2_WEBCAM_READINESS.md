# SignBridge AI — Phase 2 Webcam Readiness
## Pre-Integration Quality Gate, Rejection Behavior Audit, and Frontend Interface Requirements

**Date:** 2026-11-23  
**Role:** Principal Machine Learning Engineer & Computer Vision Systems Architect  
**Project:** SignBridge AI  
**Milestone:** Phase 2, Step 3.1 — Model Validation & Pre-Webcam Quality Gate  
**Target Module:** `SignBridgeAI/src/alphabet/predict.py`  

---

## 1. Executive Summary & Readiness Gate Verdict

Before integrating the Phase 2 alphanumeric recognition engine into the live webcam interface or Streamlit frontend, a rigorous pre-integration quality audit was performed on `AlphabetPredictor`.

### High-Level Verdict:
- **Is the model suitable for experimental webcam evaluation?**  
  **CONDITIONAL YES** — The model operates with excellent sub-millisecond inference latency ($<0.5$ ms per frame) and achieves **87.5% Top-3 accuracy** across unseen test signers.
- **Can it be wired directly into the webcam UI in its current state without guards?**  
  **STRICTLY NO.** The current inference wrapper lacks missing-hand rejection, confidence threshold gating, and temporal smoothing. Wiring it unshielded would cause the application to spam false character predictions (specifically `'O'`) even when the user's hands are off-screen.

---

## 2. Rejection Behavior & Failure Mode Audit

We subjected `AlphabetPredictor.predict_static` to edge-case stress tests:

### Test Case 1: Missing Hands (All Zeros Input, `presence_mask = [0, 0]`)
- **Observed Output:**
  ```python
  [('O', 0.2983), ('C', 0.1867), ('D', 0.1679)]
  ```
- **Defect Analysis:** When no hands are detected in the webcam frame, the system passes an all-zero vector $[0, \dots, 0]$ into `AlphabetMLP`. Because the linear layers have non-zero bias terms, the network outputs a pseudo-prediction of letter **'O'** with ~30% probability!
- **User Experience Consequence:** An idle user sitting in front of the webcam with hands on their lap would experience continuous character spam of `'O'` into their text buffer.

### Test Case 2: Out-of-Distribution (OOD) Input (Random Landmark Noise)
- **Observed Output:**
  ```python
  [('A', 0.2120), ('Y', 0.1506), ('L', 0.1254)]
  ```
- **Defect Analysis:** The system has no OOD rejection or background handshape filter. Any random hand motion, scratching, or facial contact is forced into one of the 34 classes.

### Test Case 3: Confidence Calibration
- **Observed Behavior:** The model outputs raw Softmax probabilities.
- **Defect Analysis:** Deep neural networks trained with CrossEntropy are notoriously overconfident or uncalibrated. Confidence values between 0.25 and 0.40 frequently appear for completely incorrect predictions. No temperature scaling or Platt scaling has been performed.

---

## 3. Mandatory Pre-Webcam Integration Requirements

To ensure a professional, crash-free, and delightful user experience, the following four engineering guards MUST be implemented in the inference pipeline before connecting to the webcam feed:

```
 Webcam Video Stream
         │
         ▼
 MediaPipe Hand Extraction
         │
         ▼
 [Guard 1: Missing Hand Check] ──(No Hands Detected)──► Output: Neutral / None (Suppress Typing)
         │
    (Hands Present)
         ▼
 Coordinate Normalization & Palm Axis Alignment
         │
         ▼
 AlphabetMLP Forward Pass
         │
         ▼
 [Guard 2: Confidence Gating (τ ≥ 0.50)] ──(Conf < 0.50)──► Output: "Uncertain" (Do Not Commit)
         │
    (Conf ≥ 0.50)
         ▼
 [Guard 3: Temporal Moving-Average Consensus] ──(Fluctuating)──► Wait for Stability (5-frame window)
         │
    (Stable Keystroke)
         ▼
 Output Confirmed Character + Top-3 Visual Candidates
```

### 1. Guard 1: Missing Hand Early Exit
```python
if presence_mask[0] < 0.5 and presence_mask[1] < 0.5:
    return []  # Do not invoke neural network; suppress prediction completely
```

### 2. Guard 2: Minimum Confidence Thresholding ($\tau = 0.50$)
Predictions with Top-1 confidence $< 0.50$ must be flagged as `low_confidence` and withheld from the automatic typing buffer.

### 3. Guard 3: Temporal Window Consensus & Debouncing
Webcam input operates at 30 FPS. A human fingerspelling a letter holds the handshape for $\sim 300\text{--}500$ ms ($9\text{--}15$ frames). A 5-frame sliding window voting buffer must confirm that the same character is predicted in at least 4 out of 5 consecutive frames before committing the letter to the text accumulator.

### 4. Guard 4: Interactive Top-3 Candidate UI Pill
Because Top-3 accuracy on unseen signers is **87.50%** (vs 58.33% Top-1), the frontend UI must display the Top-3 candidate letters as clickable chips below the active character box (e.g., `[ B (82%) | H (11%) | F (4%) ]`), allowing the user to tap an alternative letter if the Top-1 candidate is incorrect.

---

## 4. UI/UX Dual-Engine Mode Switch

SignBridge AI's existing Live Translate view is designed for Phase 1 whole-word signs (e.g., "HELLO", "THANK YOU", "HELP").
When integrating Phase 2 alphabet recognition:
1. **Explicit Mode Toggle:** The sidebar or top toolbar must provide an explicit segmented control:
   - **Mode A: Isolated Word Signs (Phase 1 BiLSTM — 25 Signs)**
   - **Mode B: Alphabet & Numerals Fingerspelling (Phase 2 MLP — A–Z, 0–9)**
2. **Distinct Text Accumulation:**
   - Word mode updates complete translated gloss sentences.
   - Alphabet mode appends individual characters to an interactive typing text area with backspace, space, and clear buttons.

---

## 5. Final Quality Gate Decision

| Quality Gate Dimension | Current Status | Integration Clearance |
| :--- | :---: | :---: |
| **Model Weight Integrity** | Verified (0 NaN, 0 Inf, 21,122 params) | **PASSED** |
| **Inference Latency** | $< 0.5$ ms (CUDA) / $< 1.2$ ms (CPU) | **PASSED** |
| **Top-3 Unseen Generalization** | 87.50% (Signer 6) | **PASSED** |
| **Missing Hand Rejection** | Deficient (outputs 'O' on zero input) | **BLOCKING — Must patch in predict.py** |
| **Confidence Thresholding** | Unimplemented (forces low-conf predictions) | **BLOCKING — Must patch in predict.py** |
| **Dynamic J/Z Reliability** | 50.0% (1/2 correct) | **EXPERIMENTAL ONLY — Exclude from auto-type** |

### Verdict:
**PROCEED TO PHASE 2, STEP 4 WITH DEFENSIVE INFERENCE GUARDS.**  
The next development task should implement the guarded inference pipeline and wire the dual-mode alphabet interface into the live webcam view.
