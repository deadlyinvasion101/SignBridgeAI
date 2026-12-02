# SignBridge AI — Comprehensive Project Gap Analysis

**Date:** 2026-11-22  
**Role:** Senior AI/ML Engineer & Technical Project Architect  
**Repository State:** Phase 1 Isolated Pilot Completed; Phase 2 & 3 Foundations Scaffolding  
**Hardware Profile:** NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB VRAM), CUDA 12.4, Python 3.13.17  

---

## 1. Executive Summary & Verification Matrix

This audit evaluates the codebase strictly against running code, physical checkpoint tensors, and reproducible evaluations. Capabilities are categorized into five verified states:
* **IMPLEMENTED AND VERIFIED:** Executed on actual data; outputs, metrics, and contracts confirmed.
* **IMPLEMENTED BUT NOT VERIFIED:** Code exists and runs in unit tests, but lacks production scale validation.
* **PARTIALLY IMPLEMENTED:** Scaffolded or functional for pilot scope, but missing architectural prerequisites for general ISL.
* **MISSING:** Planned or reported capability with no executable code in the repository.
* **BROKEN:** Code exists but fails at runtime due to missing dependencies, unhandled exceptions, or schema mismatches.

| Component / Subsystem | Current Status | Primary Evidence / Technical Finding |
| :--- | :---: | :--- |
| **Selective Dataset Ingestion (`download.py`)** | IMPLEMENTED AND VERIFIED | Successfully downloaded 498 videos across 25 classes using HTTP Range requests with CRC32 verification. |
| **Dataset Splits & Manifest (`splits.py`, `manifest.csv`)** | IMPLEMENTED AND VERIFIED | 498 records partitioned (358 train, 45 val, 95 test). Verified 0 missing, 0 corrupt. |
| **Signer Independence in Splits** | **PARTIALLY IMPLEMENTED (UNVERIFIED)** | Splits follow INCLUDE recording numbers (`MVI_XXXX.MOV`), not isolated signer IDs. Train/test signer overlap is likely. |
| **108-D Coordinate Processing (`processor.py`)** | IMPLEMENTED AND VERIFIED | Min-max scaled to `[-1, 1]` on X/Y; linear temporal resampling to 64 frames. 5/5 unit tests pass. |
| **MediaPipe Tasks Extractor (`landmarks.py`)** | IMPLEMENTED AND VERIFIED | MediaPipe Vision Tasks (`hand_landmarker.task`, `pose_landmarker_full.task`) streaming extraction verified across 498 videos. |
| **Sequence Data Augmentation (`augment.py`)** | IMPLEMENTED AND VERIFIED | Coordinate jitter ($\sigma=0.015$), spatial scaling, temporal stretch, frame dropout tested and verified. |
| **Dataset Loader with RAM Cache (`dataset.py`)** | IMPLEMENTED AND VERIFIED | In-memory `.npy` caching yields sub-second epoch times on RTX 4050 GPU. |
| **BiLSTM + Additive Attention Model (`bilstm_attention.py`)** | IMPLEMENTED AND VERIFIED | Exact parameter count: **2,530,801**. Clean forward pass; attention weights sum to 1.0. |
| **GPU Training Loop (`train.py`)** | IMPLEMENTED AND VERIFIED | Convergence at Epoch 11 (97.78% Val Acc); finished 26 epochs in 9.4s on RTX 4050. Checkpoint saved. |
| **Test Set Evaluation (`evaluate.py`)** | IMPLEMENTED AND VERIFIED | Exactly reproduces **93.68% Top-1 (89/95)** and **98.95% Top-3 (94/95)** on held-out test split. Confusion matrix plotted. |
| **Local Video & Webcam Inference (`predict.py`)** | IMPLEMENTED AND VERIFIED | OpenCV streaming with HUD overlay, confidence bar, and Top-3 predictions verified on real test clips. |
| **Prediction Stability / Debouncing** | PARTIALLY IMPLEMENTED | Rolling buffer of 40 frames exists, but temporal smoothing / hysteresis filter is missing; sensitive to boundary transitions. |
| **ONNX Export (`export_onnx.py`)** | **BROKEN** | Script exists, but execution fails with `ModuleNotFoundError: No module named 'onnx'`. No `.onnx` file exists. |
| **Web Dashboard / UI (`app/`)** | **MISSING** | `SignBridgeAI/app/` contains only `.gitkeep`. No Streamlit, Gradio, or WebRTC interface exists. |
| **Video Upload Web Functionality** | **MISSING** | Video file input exists only via CLI argument `--source <file>`. No drag-and-drop web upload. |
| **ISL Manual Alphabet (A–Z) Model** | **MISSING** | No alphabet training pipeline or alphabet dataset ingested yet. |
| **Continuous Fingerspelling Recognition** | **MISSING** | No CTC loss, character error rate (CER) metrics, or coarticulation decoders implemented. |
| **Continuous Sign Segmentation** | **MISSING** | Current pipeline assumes pre-segmented isolated video clips. No boundary detection or transition segmentation. |
| **Gloss-to-English Translation (`translator.py`)** | PARTIALLY IMPLEMENTED | Handcrafted heuristic table covers 25 pilot signs; Groq LLM integration scaffolded but untested with live key. Lacks general grammar, negation, and uncertainty modeling. |
| **Text-to-Speech (TTS) Engine** | **MISSING** | No audio synthesis engine (e.g., `pyttsx3`, `edge-tts`, Web Speech API) integrated. |

---

## 2. In-Depth Model & Benchmark Reliability Audit

### 2.1 Checkpoint Integrity & Parameter Discrepancy
* **Checkpoint File:** `SignBridgeAI/checkpoints/bilstm_best.pt` (30,407,302 bytes, SHA-256 verified).
* **Architecture Verification:**
  * Input LayerNorm: 216 params
  * Layer 0 BiLSTM: 749,568 params
  * Layer 1 BiLSTM: 1,576,960 params
  * Bahdanau Additive Attention: 65,792 params
  * Classifier Head: 138,265 params
  * **Verified Total Parameters:** **2,530,801** (All trainable).
  * *Discrepancy Note:* Earlier project notes cited 2,525,209 parameters (a difference of 5,592 parameters), caused by an earlier head variant without batch normalization weights. The actual checkpoint has 2,530,801 parameters.

### 2.2 Reproduction of Benchmark Metrics
Direct evaluation of `bilstm_best.pt` on the 95 held-out test feature vectors (`datasets/metadata/manifest_features.csv`) yields:
* **Top-1 Test Accuracy:** **93.6842%** (89 / 95 correct).
* **Top-3 Test Accuracy:** **98.9474%** (94 / 95 correct).
* **Macro Precision:** 0.9542
* **Macro Recall:** 0.9413
* **Macro F1-Score:** 0.9329
* **Execution Duration:** 4.32 ms per sequence on RTX 4050 GPU (231 inferences/sec).

### 2.3 Split Leakage & Signer Independence Concern
* **Finding:** The 498 video clips in `manifest.csv` originate from the AI4Bharat INCLUDE dataset. The split allocations (`splits.py`) followed the original INCLUDE split indices (`include_train.txt`, `include_val.txt`, `include_test.txt`).
* **Critical Vulnerability:** Inspection of raw camera indices (`MVI_XXXX.MOV`) shows sequential numbering distributed across train, val, and test partitions (e.g. `Alright` has takes `37, 38, 40` in train and `43, 44` in test).
* **Engineering Verdict:** **Signer independence is UNVERIFIED.** The dataset likely contains the same signers performing the same gestures across train and test partitions under identical studio lighting and backgrounds. While the exact video recordings are strictly disjoint (0 duplicate files), performance on novel signers in uncontrolled real-world environments will be lower than the laboratory 93.68% benchmark.

---

## 3. Feature Representation Audit

### 3.1 Landmark Geometry & Limitations
The current 108-dimensional feature vector consists of:
$$\mathbf{x}_t = [\text{Pose}_{11..22} \ (24) \mid \text{LeftHand}_{0..20} \ (42) \mid \text{RightHand}_{0..20} \ (42)]$$

#### Identified Structural Flaws:
1. **Loss of Global Inter-Part Spatial Topology:**
   `normalize_part()` scales each body component (pose, left hand, right hand) **independently** into $[-1, 1]$. Consequently, the spatial relationship of the hand relative to the chest, chin, forehead, or opposite hand is partially collapsed. A sign performed at the forehead vs. at the waist retains similar normalized hand coordinates.
2. **Absence of Depth ($Z$-Coordinates):**
   Only $(x, y)$ planar coordinates are extracted. Forward thrusts (crucial for signs moving toward the camera) are invisible.
3. **Absence of Kinematic Features:**
   First and second temporal derivatives (velocity $\mathbf{v}_t = \mathbf{x}_t - \mathbf{x}_{t-1}$ and acceleration $\mathbf{a}_t = \mathbf{v}_t - \mathbf{v}_{t-1}$) are not explicitly computed, forcing the recurrent layers to approximate kinematics.
4. **Absence of Facial & Non-Manual Markers:**
   MediaPipe Face Mesh (468 landmarks) is entirely omitted. In natural ISL, grammatical mood, negation, questions, and emotional modifiers are conveyed through eyebrow raises, head tilts, and mouth shapes.
5. **Sufficiency for Future Milestones:**
   * **Isolated 25 Words:** SFFICIENT (Empirically verified at 93.68%).
   * **Static Manual Alphabet (A–Z):** INSUFFICIENT for subtle single-hand finger configurations (e.g., distinguishing 'M', 'N', 'T', 'S' where finger tucks require high-resolution relative palm geometry).
   * **Dynamic Alphabet Letters ('J', 'Z'):** INSUFFICIENT without explicit trajectory tracking.
   * **Continuous Fingerspelling:** INSUFFICIENT without coarticulation modeling and character boundary localization.

---

## 4. ONNX & Deployment Audit

* **File Status:** `SignBridgeAI/checkpoints/bilstm_model.onnx` does NOT exist.
* **Failure Cause:** Running `export_onnx.py` triggers `ModuleNotFoundError: No module named 'onnx'`. PyTorch requires the protobuf-based `onnx` library to serialize the Open Neural Network Exchange graph.
* **Runtime Parity:** Cannot be evaluated until `onnx` and `onnxruntime-gpu` are installed.
* **PyTorch Benchmark (Current Deployment Baseline):**
  * Model Loading Time: 25.7 ms (CPU) / 169.7 ms (GPU).
  * Latency: 12.01 ms / seq on Intel CPU (~83 FPS); 4.32 ms / seq on RTX 4050 GPU (~231 FPS).
  * Memory Consumption: 46.99 MB VRAM.

---

## 5. Translation Pipeline Audit

The translation engine (`SignBridgeAI/src/translation/translator.py`) was evaluated against linguistic requirements:
* **Gloss Mapping vs. Sentence Generation:** The local rule engine is an expanded template mapper. It constructs simple sentences for predictable 2-word and 3-word combinations (e.g., `["FATHER", "DOCTOR"]` $\rightarrow$ `"Father is a doctor."`).
* **Negation:** **BROKEN / UNSUPPORTED.** Glosses containing negation markers (e.g. `["NOT", "HAPPY"]`) are mapped as `"Not happy."` rather than syntactically correct English (*"I am not happy"* or *"He is unhappy"*).
* **Questions:** Only hardcoded for `HOW-ARE-YOU`. Wh-questions (`WHAT`, `WHERE`, `WHO`) are unhandled.
* **Uncertainty & Hallucination Risk:** The LLM branch lacks confidence thresholding. If an upstream classifier feeds a noisy sequence of glosses, the LLM will hallucinate a fluent-sounding English sentence that completely contradicts the signer's actual meaning.

---

## 6. Engineering Risks & Technical Debt

1. **Lack of Web Interface:** The current inference engine relies on OpenCV desktop windows (`cv2.imshow`), which cannot run in browser environments or headless cloud servers.
2. **Missing Alphabet Pipeline:** Fingerspelling cannot function without a dedicated character-level model.
3. **Absence of Continuous Stream Segmentation:** Feeding uninterrupted live video directly into an isolated sequence classifier results in repeated classifications of transitional movements (pre-sign and post-sign rest positions).
