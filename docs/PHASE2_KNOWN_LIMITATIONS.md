# SignBridge AI — Phase 2 Known Limitations
## Honest Inventory of Architectural, Dataset, and Operational Boundaries

**Date:** 2026-11-23  
**Role:** Principal ML Engineer & Quality Gate Auditor  
**Project:** SignBridge AI  
**Milestone:** Phase 2, Step 4 — Guarded Alphabet Inference Engine & Webcam Integration  

---

## 1. Executive Summary

SignBridge AI's Phase 2 introduces experimental fingerspelling and numeral recognition. While functional for interactive testing with an **87.50% Top-3 accuracy** on unseen signers, the system is an **experimental baseline**, not a consumer production release.

To maintain scientific integrity and prevent misleading user expectations, this document provides an honest, comprehensive disclosure of all known system limitations.

---

## 2. Inventory of Current Limitations

### 1. Digit '0' is Unsupported
- **Limitation:** The system does not recognize the digit 0.
- **Root Cause:** The primary ISLAN dataset collected numbers 1 through 10. No captures of digit 0 exist in the repository.
- **Remediation Plan:** Capture genuine single-handed ISL zero gestures from $\ge 10$ signers per `PHASE2_DATA_COLLECTION_PROTOCOL.md` before adding digit 0 to the model.

### 2. Unseen-Signer Evaluation on Numbers is Zero
- **Limitation:** Unseen-signer generalization on numbers 1–10 has never been evaluated on a held-out test split.
- **Root Cause:** In the source ISLAN dataset, Signer 6 was recorded only for letters A–Z. Numbers 1–10 exist only for Signers 1 through 5.
- **Remediation Plan:** Record numeral test sets for Signer 6 and new signers.

### 3. Dynamic Gestures (J and Z) Are Experimental Prototypes
- **Limitation:** Letters J and Z achieve only 50.0% accuracy on held-out test data and cannot be automatically committed to text.
- **Root Cause:** The dynamic dataset contains only 12 total physical videos across all 6 signers. Non-parametric 1-NN Dynamic Time Warping (DTW) cannot capture the natural speed and perspective variations of arbitrary users from 4 reference templates.
- **Operational Guard:** Dynamic matches appear strictly as experimental suggestions requiring manual user confirmation.

### 4. Perspective & Wrist Orientation Sensitivity
- **Limitation:** Top-1 accuracy drops if the user signs with the hand tilted $>30^\circ$ relative to the camera.
- **Root Cause:** MediaPipe coordinates are normalized for wrist translation and palm scale, but are **not canonicalized for in-plane wrist-to-middle-MCP orientation**.
- **Diagnostic Finding:** In Step 3.1, rotating Signer 6's landmarks by $+45^\circ$ boosted Top-1 accuracy from 58.33% to **87.50%**.
- **Strict Rule Observed:** In Step 4, we strictly avoided hardcoding a $+45^\circ$ bias into inference. Instead, palm-axis canonicalization is documented as a principled preprocessing enhancement for the next retraining iteration.

### 5. Confusable Signs Under Monocular 2D Projection
- **Limitation:** Certain sign pairs experience cross-classification:
  - **Numeral '2' vs. Letter 'V':** Both feature extended index and middle fingers. In ISL, '2' faces inward (toward signer) while 'V' faces outward (toward camera). Monocular depth estimation often blurs this distinction.
  - **Numeral '6' vs. Letter 'W':** Both present 3 extended digits in certain regional dialects.
  - **Letters 'M', 'N', and 'T':** Differ by the number of fingers folded over the thumb. In planar projections, the thumb is self-occluded.
- **Operational Guard:** Top-3 candidate chips let the user select the intended character with one click.

### 6. Uncalibrated Model Confidence Scores
- **Limitation:** Confidence scores are raw Softmax probabilities from a neural network trained with CrossEntropy. They do not represent statistically calibrated Bayesian posterior probabilities.
- **Operational Guard:** The UI explicitly labels all confidence values as **"HEURISTIC MODEL SCORE (UNCALIBRATED)"**.

### 7. Isolated Handshape Focus (Continuous Fingerspelling Not Solved)
- **Limitation:** The system requires holding each handshape steady for $\sim 150\text{--}300$ ms. It does not transcribe fluid, continuous, rapid fingerspelling or coarticulated sign transitions.
- **Operational Guard:** The 5-frame consensus filter requires 4 matching predictions before proposing a character, preventing erratic frame dropouts from injecting random characters.

---

## 3. Summary of Operational Guardrails Implemented in Step 4

| Vulnerability Identified in Audit | Engineering Guardrail Implemented |
| :--- | :--- |
| Emitting false `'O'` on empty frames | **Guard A:** No-hand suppression drops all-zero frames immediately. |
| Crashing on tracking glitches | **Guard B:** Feature validation rejects `NaN`, `Inf`, and shape errors safely. |
| Forcing low-confidence characters | **Guard C:** Heuristic threshold $\tau \ge 0.50$ gates character proposal. |
| Erroneous Top-1 ambiguity | **Guard D:** Top-3 candidate buttons allow human-in-the-loop correction. |
| Frame jitter and noise | **Guard E:** 5-frame moving consensus voter requires 4/5 agreement. |
| Character spam during sustained pose | **Guard F:** Sustained pose duplicate lock with neutral-state re-arm. |
| Unreliable dynamic J/Z insertion | **Guard G:** Manual confirmation required for dynamic trajectory suggestions. |
| Number 10 aliased to zero | **Part 2:** Canonical label restored to `"10"`; digit 0 labeled unsupported. |
| Breaking Phase 1 Word Signs | **Part 9:** Zero modification to Phase 1 models, checkpoints, or routes. |
