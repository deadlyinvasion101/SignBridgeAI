# SignBridge AI — Known Issues, Technical Debt & Risk Registry

**Date:** 2026-11-23  
**Project:** SignBridge AI (Final-Year B.Tech CSE Project)  
**Classification:** Engineering Audit & Vulnerability Assessment  

---

## 1. High-Impact Machine Learning & Perception Risks

### Risk 1: Phase 2 Unseen-Signer Generalization Drop (Critical)
* **Observed Reality:** While `AlphabetMLP` reaches 85.78% accuracy on training data and 70.69% on validation data, it drops sharply to **58.33% Top-1 accuracy on held-out test Signer 6**. Macro F1 on Signer 6 is only **0.4861**.
* **Root Cause:**
  1. **Lack of Wrist Orientation Invariance:** Current feature extraction normalizes coordinates relative to the wrist $(x - x_0, y - y_0)$ and scales by palm distance, but **does not rotate the hand to a canonical axis**. If Signer 6 holds their hand at a $30^\circ$ tilt compared to Signers 1–4, the coordinate vector shifts into a different feature subspace.
  2. **Inter-Sign Similarity:** Static letters with subtle finger tucks (e.g., `A` vs `S`, `M` vs `N`, `K` vs `V`) exhibit severe confusion without orientation alignment.
* **Mitigation:** Implement Canonical Palm-Vector Rotation in Step 2 followed by angular coordinate augmentation ($\pm 15^\circ$) and retraining.

---

### Risk 2: Dynamic J & Z Trajectory Under-Sampling (High)
* **Observed Reality:** Dynamic evaluation in `evaluation_metrics.json` shows:
  - Validation (Signer 5): 2/2 correct (100%), but low confidences (0.35 on J, 0.49 on Z).
  - Held-out Test (Signer 6): **1/2 correct (50%)**, where J was misclassified as Z with 0.158 confidence.
* **Root Cause:**
  - Total physical dynamic samples in the entire ISLAN dataset: **12 videos** (6 for J, 6 for Z).
  - 8 used for DTW template averaging, 2 for validation, 2 for test.
  - DTW Euclidean distance matching on 16 frames is hypersensitive to signer stroke scale and speed.
* **Mitigation:** Retain J and Z as requiring explicit user confirmation in the live UI; augment trajectory curves synthetically; defer final dynamic letter sequence decoding to the Phase 3 CTC model.

---

### Risk 3: Numeral 0 Absence & Numeral 10 Mapping Semantics (High)
* **Observed Reality:**
  - The source ISLAN dataset contains numbers **1 through 10**, not 0 through 9.
  - Label `10` is a two-handed gesture with 10 extended fingers ($5 + 5$).
  - Digit `0` (single-handed closed loop with thumb) does **not exist anywhere in the physical dataset**.
  - Held-out test Signer 6 contains **0 numeral samples** (only letters A–Y were recorded). Consequently, unseen-signer generalization for numerals is currently unverified.
* **Mitigation:**
  - Codebase explicitly treats digit `0` as `UNSUPPORTED_CLASS`.
  - Label index 0 maps correctly to cardinal number `10`.
  - Phase 2 retraining must incorporate synthetic or newly recorded single-handed '0' handshapes.

---

### Risk 4: Phase 1 Pre-Trimmed Gesture Boundary Assumption (Medium)
* **Observed Reality:** Phase 1 BiLSTM model achieves 93.68% accuracy on 95 test videos, but all 95 videos were pre-trimmed isolated sign executions.
* **Vulnerability:** When applied to continuous or conversational signing, the model cannot identify where a sign starts or stops. The sliding window debouncer requires a ~1 second hold in neutral position to stabilize.
* **Mitigation:** Implement continuous sign segmentation (Milestone 4) using optical flow and landmark velocity thresholding.

---

## 2. Software Architecture & Runtime Environment Risks

### Risk 5: MediaPipe C++ Serial Dispatcher Shutdown Deadlock on Windows Python 3.13 (Medium)
* **Observed Reality:** During heavy pytest execution where multiple test modules instantiate and destroy `HandLandmarker` or `PoseLandmarker` instances within the same process, Windows Python 3.13 occasionally raises a native C++ fatal exception:
  `Windows fatal exception: code 0xc0000008` inside `mediapipe_c_utils.py` line 142 during `hand_landmarker.close()`.
* **Root Cause:** MediaPipe's C++ native worker thread dispatcher hits a race condition during Python 3.13 garbage collection on Windows.
* **Mitigation:**
  - Share long-lived detector instances via module-scoped fixtures rather than destroying instances per test.
  - In production Streamlit, maintain detectors in `st.session_state` to avoid recreation.

---

### Risk 6: English Translation Dependency on External Cloud API (Medium)
* **Observed Reality:** `src/translation/translator.py` contains a local rule engine that handles ~10 specific grammar templates (e.g. `GOOD-MORNING`, `HOW-ARE-YOU`, pronouns + adjectives). For unrestricted sentences, it falls back to the Groq API (Llama 3.1-8B).
* **Vulnerability:** If the machine lacks internet connectivity or the user does not provide `GROQ_API_KEY`, complex sentence translations fail to grammaticalize and return verbatim capitalized gloss strings.
* **Mitigation:** Phase 6 will train an offline, lightweight seq2seq neural translation model (e.g., quantized MarianMT or T5-small) fine-tuned on ISL gloss-English pairs.

---

### Risk 7: Model Evaluation UI Incomplete (Low Risk / Immediate Fix)
* **Observed Reality:** `model_evaluation.py` only surfaces Phase 1 (25-word signs). Phase 2 evaluation metrics, confusion matrix, and training curves are locked inside `evaluation_metrics.json` on disk and not visible to examiners.
* **Mitigation:** Execute Step 1B to add the dual-mode evaluation toggle.
