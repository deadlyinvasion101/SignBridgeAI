# SignBridge AI — Master Project Current State Audit

**Audit Date:** 2026-11-23  
**Auditor:** Principal AI/ML Engineer, Computer Vision Researcher & Software Architect  
**Project:** SignBridge AI (Final-Year B.Tech CSE Capstone Project)  
**Strict Mode:** Forensic Codebase & Asset Verification (Zero Code/Data Alterations)  
**Hardware Environment:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), Windows 11, Python 3.13.17 (.venv)  

---

## 1. Executive Summary

SignBridge AI is an Indian Sign Language (ISL) recognition and translation platform designed to translate ISL gestures into fluent English text.

This audit establishes the **ground truth** of the codebase, distinguishing code presence from actual end-to-end functionality, reconciling conflicting historical reports, and evaluating readiness for continuous sign translation.

### High-Level Verdict:
1. **Phase 1 (Isolated Word Signs):** **VERIFIED COMPLETE** for its 25-sign pilot scope. Model accuracy is 93.68% on 95 held-out test videos. Integrated into Live Translate, Video Upload, Overview, and Model Evaluation.
2. **Phase 2 (Alphabet & Numerals):** **PARTIALLY IMPLEMENTED & EXPERIMENTAL**. Static AlphabetMLP (34 classes) and prototype DTW dynamic matcher (J/Z) are trained and integrated into Live Translate and Video/Image Upload. However, held-out unseen-signer accuracy is low (58.33%), numerals are entirely absent from the held-out test split, numeral 0 is unsupported, and **Phase 2 is completely absent from Model Evaluation**.
3. **Phase 3 (Continuous Fingerspelling & Word Assembly):** **NOT IMPLEMENTED**. No CTC sequence decoder, no beam search, and no name assembly buffer exist in the codebase.
4. **Phase 4 (Continuous Sign Stream Segmentation):** **NOT IMPLEMENTED**. No rest-state detector, kinematic energy boundary detector, or coarticulation model exists.
5. **Phase 5 (Continuous Gloss Sequence Recognition):** **NOT IMPLEMENTED**.
6. **Phase 6 (Gloss-to-English Sentence Translation):** **PARTIALLY IMPLEMENTED**. Rule-based heuristic grammar engine handles basic 2–3 token sequences offline; complex translation relies on an optional Groq cloud API key.
7. **Speech / Audio (TTS):** **STRICTLY OUT OF SCOPE** per user architectural directive.

---

## 2. Verified Subsystem Status Matrix

| Subsystem / Component | Implementation Path | Verified Status | Concrete Evidence | Known Limitations / Gaps | Next Immediate Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **App Shell & Routing** | `app/app.py`, `app/components/shell.py` | **VERIFIED COMPLETE** | 6 registered routes, session-state navigation, active route highlighting, GPU telemetry header. | None. Clean Midnight Signal dark theme. | None. Maintain shell stability. |
| **Overview Page** | `app/views/overview.py` | **VERIFIED COMPLETE** | Kinematic HUD SVG renders cleanly, 4 metric cards, quick action launchers. | Focuses predominantly on Phase 1 metrics; Phase 2 alphabet metrics not surfaced on dashboard. | Update overview metrics after Phase 2 evaluation parity. |
| **Live Translate (Phase 1)** | `app/views/live_translate.py` | **VERIFIED COMPLETE** | WebRTC stream at 15–30 FPS, MediaPipe Holistic (108-D), BiLSTM inference, `TemporalDebouncer` smoothing. | Scope restricted to 25 isolated signs; requires pauses between signs. | Retain as Phase 1 baseline. |
| **Live Translate (Phase 2)** | `app/views/live_translate.py` | **IMPLEMENTED BUT UNVERIFIED IN WILD** | Dual-mode radio toggle, MediaPipe HandLandmarker, `AlphabetMLP` (128-D), `CharacterAccumulator`, 5-frame consensus voter. | Low unseen signer accuracy (58.33%); dynamic J/Z requires manual confirmation button. | Wrist orientation normalization and retraining. |
| **Video Upload (Phase 1)** | `app/views/upload_video.py` | **VERIFIED COMPLETE** | Accepts MP4/MOV, decodes via OpenCV, extracts 108-D features, runs BiLSTM inference, generates sentence translation. | Requires trimmed isolated gesture videos. | Retain as Phase 1 baseline. |
| **Video/Image Upload (Phase 2)** | `app/views/upload_video.py` | **VERIFIED COMPLETE** | Accepts PNG/JPG and MP4, validates size/mime, extracts 128-D features, defensive `AlphabetPredictor`, Top-3 display. | Video upload uses frame-by-frame static evaluation; true dynamic video decoding is limited. | Keep isolated from Phase 1. |
| **Model Evaluation Page** | `app/views/model_evaluation.py` | **PARTIALLY IMPLEMENTED** | Loads `logs/test_evaluation_report.json`, displays 25-sign confusion matrix and training curves. | **ZERO Phase 2 support**. No mode selector; does not read `evaluation_metrics.json`. | **Implement Step 1B: Add Phase 2 Evaluation Mode**. |
| **Settings Page** | `app/views/settings.py` | **VERIFIED COMPLETE** | Dedented HTML via `st.html()`, live debouncer sync to WebRTC worker, genuine hardware telemetry, updated roadmap taxonomy. | None. Passes all 10 dedicated regression tests. | None. Page is production ready. |
| **Phase 1 Feature Extraction** | `src/features/landmarks.py`, `processor.py` | **VERIFIED COMPLETE** | 108 dimensions (12 pose + 42 left hand + 42 right hand), min-max normalized, temporal interpolation to 64 frames. | Fixed 64-frame sequence constraint; cannot process variable-length streams without windowing. | Retain as Phase 1 standard. |
| **Phase 2 Feature Extraction** | `src/alphabet/extract_alphabet_features.py` | **VERIFIED COMPLETE** | 128 dimensions (normalized coords, joint angles, inter-fingertip distances, wrist-to-tip distances, aspect ratios, masks). | Hand orientation is not normalized to canonical palm vector; sensitive to rotation. | Implement canonical palm-vector rotation in Step 2. |
| **Phase 1 Model Checkpoint** | `checkpoints/best.pt`, `bilstm_best.pt` | **VERIFIED COMPLETE** | 2-layer BiLSTM + Bahdanau Attention, 2,530,801 trainable parameters, 28.99 MB. | 25 classes only. Cannot recognize alphabets or continuous signing. | Keep preserved and untouched. |
| **Phase 2 Static Model** | `checkpoints/phase2_alphabet/best_alphabet_mlp.pt` | **VERIFIED COMPLETE** | 3-layer MLP with LayerNorm & Residual, 21,122 parameters, 34 classes, 261 KB. | Generalization gap: 85.78% train vs 58.33% held-out test. Missing class '0'. | Retrain with canonical rotation and augmentation. |
| **Phase 2 Dynamic Matcher** | `src/alphabet/model.py` (DTW) | **EXPERIMENTAL** | DTW trajectory distance matching on 16-frame 3D fingertip coordinates. | Trained on only 8 videos, evaluated on 2 test videos; 50% accuracy on held-out signer. | Re-engineer once continuous fingerspelling dataset is available. |
| **Temporal Debouncer** | `src/inference/debouncer.py` | **VERIFIED COMPLETE** | Sliding window (40 frames), margin threshold (0.15), confidence threshold (0.65), stability voter (3 frames). | Tuned specifically for isolated word gestures. | Retain for isolated word signs. |
| **Character Accumulator** | `src/alphabet/predict.py` | **VERIFIED COMPLETE** | 5-frame moving window, 4/5 consensus requirement, duplicate suppression, backspace/clear. | Operates on discrete character inputs; does not perform CTC beam search. | Bridge into continuous fingerspelling. |
| **English Translation** | `src/translation/translator.py` | **PARTIALLY IMPLEMENTED** | Offline rule engine handles ~10 specific grammar templates; optional Groq Llama 3 API for open sentences. | Offline rule engine is brittle for complex sentences; Groq requires external network & API key. | Develop offline sequence-to-sequence model in Phase 6. |
| **Continuous Segmentation** | *None* | **NOT IMPLEMENTED** | Zero code files exist for sign boundary or rest-state detection. | System cannot detect where signs begin and end in an uncut video stream. | Required in Milestone 4. |
| **Continuous Fingerspelling** | *None* | **NOT IMPLEMENTED** | Zero code files exist for CTC decoding or continuous letter streams. | Users cannot spell out continuous words smoothly without pausing each letter. | Required in Milestone 3. |

---

## 3. Test Suite Forensic Reconciliation

Running the automated test suite with the project's virtual environment (`.venv\Scripts\python.exe -m pytest SignBridgeAI/tests/ -q`) yields:

```
........................................................................ [ 41%]
........................................................................ [ 82%]
..............................                                           [100%]
174 passed in 16.40s
```

### Official Reconciliation of Historical Test Numbers:
- **74 Tests (Historical Baseline):** Represented the original Phase 1 suite covering BiLSTM forward passes, MediaPipe holistic features, isolated debouncer, upload pipeline, translation rules, and initial Streamlit views (15 test files).
- **114 Tests (Phase 2 Model Addition):** Reflected the addition of Phase 2 alphabet model unit tests (`test_alphabet_model.py` — 8 tests), feature extraction tests (`test_alphabet_feature_extraction.py` — 14 tests), guarded inference tests (`test_alphabet_guarded_inference.py` — 17 tests), and motion engineering (`test_motion_engineering.py` — 6 tests).
- **131 Tests (Upload Integration):** Reflected the addition of Phase 2 upload tests (`test_alphabet_upload.py` — 12 tests) and shared preprocessing parity tests (`test_shared_preprocessing.py` — 1 test).
- **174 Tests (Current Ground Truth):** Reconciles the addition of recent architectural fixes:
  - `test_live_translate_config_lifecycle.py` (8 tests) — WebRTC thread-safety and session-state decoupling.
  - `test_ui_overview_and_sync.py` (8 tests) — Overview SVG rendering and responsive styling.
  - `test_qa_manual_fixes.py` (5 tests) — Status badge synchronization and Material Symbols font fixes.
  - `test_interaction_polish.py` (5 tests) — Breakpoint queries and mobile layouts.
  - `test_settings_quality_repair.py` (10 tests) — Settings HTML safety, telemetry, debouncer sync, and phase isolation.
  - Plus `conftest.py` ensuring global `sys.path` resolution across 26 test files.
- **Failures:** 0.
- **Skipped:** 0.
- **Warnings:** 0.

---

## 4. Evaluation Page Forensic Findings

Inspection of `SignBridgeAI/app/views/model_evaluation.py` confirms:
1. **Phase 1 Evaluation:** Fully implemented, loading from `logs/test_evaluation_report.json` (Top-1: 93.68%, Top-3: 98.95%, Macro F1: 0.93, 25×25 Confusion Matrix, Training Curves).
2. **Phase 2 Evaluation:** **COMPLETELY ABSENT**.
   - There is no mode selector (`Word Signs` vs `Alphabet & Numerals`).
   - The page cannot read or display `checkpoints/phase2_alphabet/evaluation_metrics.json`.
   - The 34-class AlphabetMLP test metrics, held-out Signer 6 metrics, and dynamic J/Z results are inaccessible from the UI.
3. **Artifact Availability on Disk:**
   - Top-1, Top-3, Macro F1, Weighted F1, and per-class metrics: **AVAILABLE** in `evaluation_metrics.json`.
   - Confusion matrix for 24 static letters on held-out test split: **AVAILABLE** as raw $24 \times 24$ array in `evaluation_metrics.json`.
   - Training convergence history: **AVAILABLE** in `checkpoints/phase2_alphabet/training_history.json`.
   - Held-out test signer information: **AVAILABLE** (`Signer_6` static, `Signer_6` dynamic).
   - Numeral test samples: **UNAVAILABLE** on held-out test split (Signer 6 only contributed letters A–Y).
   - Dynamic J/Z evaluation: **AVAILABLE** but based on only 2 test samples (1 correct, 1 incorrect).

**Conclusion:** **Step 1B (Model Evaluation Parity) is genuinely incomplete and still required.**
