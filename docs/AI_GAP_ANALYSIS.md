# SignBridge AI — Technical Gap Analysis

**Date:** 2026-11-22  
**Auditor:** Principal ML Engineer, Computer Vision Architect, ISL Systems Engineer  
**Scope:** In-Depth AI Architecture Audit & Gap Identification  

---

## 1. Existing Architecture Overview

The current SignBridge AI system is structured as a **temporal landmark-based isolated gesture classification engine**:

```
Video Stream (Webcam / File)
       │
       ▼
OpenCV Frame Ingestion (15–30 FPS, BGR)
       │
       ▼
MediaPipe Tasks Vision (RunningMode.VIDEO)
  ├── PoseLandmarker (12 upper-body landmarks: shoulders, elbows, wrists, pinkies, indices, thumbs)
  └── HandLandmarker (21 landmarks left hand + 21 landmarks right hand)
       │
       ▼
Feature Processor (108 numerical coordinates per frame)
  ├── Part-wise Min-Max Normalization to [-1, 1] per axis
  └── Missing part zero-padding
       │
       ▼
Temporal Resampling / Buffer
  ├── Offline: Linear temporal interpolation to exactly T=64 frames (64, 108)
  └── Live: 40-frame sliding window with 15-frame minimum fill -> resampled to T=64
       │
       ▼
Neural Network (`BiLSTMAttention`, 2,530,801 parameters)
  ├── Input LayerNorm (108 dimensions)
  ├── 2-layer Bidirectional LSTM (input=108, hidden=256, dropout=0.3) -> (Batch, 64, 512)
  ├── Additive Attention (Bahdanau: Linear(512, 128) -> Tanh -> Linear(128, 1) -> Softmax)
  └── Classification Head: Linear(512, 256) -> BatchNorm1d -> ReLU -> Dropout(0.5) -> Linear(256, 25)
       │
       ▼
Post-Processing & Debouncing (`TemporalDebouncer`)
  ├── Softmax probability distribution
  ├── Confidence gating (threshold >= 0.65)
  ├── Margin gating (Top-1 prob - Top-2 prob >= 0.15)
  ├── Stability buffer (3 consecutive identical windows required)
  └── Duplicate suppression & neutral rest cooldown (10 frames)
       │
       ▼
Downstream Translation & UI
  ├── Gloss Token Assembly (`GlossToEnglishTranslator`)
  └── Streamlit 1.67.0 UI Shell (Overview, Live Translate, Upload, History, Eval, Settings)
```

---

## 2. Verified Capabilities

1. **High-Accuracy 25-Class Isolated Sign Recognition:**
   - Evaluated on 95 held-out test videos from the AI4Bharat INCLUDE dataset.
   - Verified test metrics: **Top-1 Accuracy = 93.68%**, **Top-3 Accuracy = 98.95%**, **Macro Precision = 0.95**, **Macro Recall = 0.94**, **Macro F1 = 0.93**.
   - Verified checkpoint: `checkpoints/best.pt` ($2,530,801$ parameters, $30.4$ MB).
2. **Deterministic Landmark Preprocessing Parity:**
   - `SignBridgeAI/tests/test_shared_preprocessing.py` validates that offline video decoding and live webcam streaming yield identical numerical tensor inputs $(B, 64, 108)$ when fed identical frames.
3. **Temporal Debouncing & Gesture Stability:**
   - 4-stage debouncer reliably prevents fluctuating predictions, rejects low-confidence noise, and disarms until the signer returns to a neutral rest position.
4. **End-to-End Video Ingestion Pipeline:**
   - Successfully extracts landmarks, resamples frames, predicts class probabilities, visualizes Bahdanau attention weights across 64 timesteps, and cleans up temporary video files.
5. **Rule-Based English Reconstructor:**
   - Offline linguistic heuristic reconstructs grammatically valid English sentences for single signs and multi-sign combinations within the 25-word pilot vocabulary.

---

## 3. Unverified Capabilities

1. **Multi-Signer Generalization on Unseen Signers:**
   - The INCLUDE dataset was recorded with ~7 deaf student signers. Signer IDs are not annotated in the dataset splits, meaning samples from the same signer appear in both training and test sets. True cross-signer generalization (zero-shot signer) remains unverified.
2. **ONNX Runtime Production Performance:**
   - An exporter script exists (`src/models/export_onnx.py`), but no pre-exported `.onnx` weight file is bundled in `checkpoints/`, and the primary application defaults to PyTorch CPU/CUDA execution.
3. **Groq Cloud LLM Translation Under Low Latency:**
   - Groq API translation is implemented in `src/translation/translator.py` as an optional fallback, but is unverified in standard offline testing due to the absence of a live API key in repository environment configs.

---

## 4. Missing Capabilities (Critical Functional Gaps)

1. **No English Manual Alphabet Recognition (A–Z):**
   - The system cannot recognize fingerspelled letters. The current 25-class model only recognizes whole-word lexical signs (e.g., `Hello`, `Hospital`, `Teacher`).
2. **No Continuous Fingerspelling Recognition:**
   - The system cannot transcribe a continuous sequence of handshapes representing letters (e.g., $S \to H \to I \to V \to A \to M$).
3. **No Unseen Proper Noun / Name Decoding:**
   - Sign languages communicate names, technical terms, and new vocabulary by fingerspelling. Because fingerspelling is absent, names cannot be transcribed.
4. **No Continuous Sign Segmentation:**
   - The current debouncer requires the signer to return their hands to a rest position between signs. In natural continuous signing, signers fluidly transition from one sign to the next without pausing (coarticulation). The system currently treats continuous streams as noise.
5. **No Continuous Gloss Sequence Recognition:**
   - The system lacks a sequence-to-sequence or CTC-based architecture capable of producing variable-length gloss sequences $(g_1, g_2, \dots, g_m)$ from continuous input video frames $(x_1, x_2, \dots, x_n)$ where $m \ll n$.
6. **No Generalized English Translation for Open-Domain ISL:**
   - The current translation engine relies on hardcoded rules specifically tailored to combinations of the 25 pilot signs. It cannot translate complex sentences, question particles, directional verbs, or spatial inflections.

---

## 5. Technical Bottlenecks

1. **Fixed-Length Resampling Assumption:**
   - Resampling every sequence to exactly 64 frames works well for isolated signs of 1–4 seconds duration. However, for continuous sentences (10–30 seconds) or rapid fingerspelling (5–10 letters per second), 64-frame fixed resampling completely destroys timing fidelity and token boundaries.
2. **2D vs 3D Coordinate Depth Ambiguity:**
   - MediaPipe Tasks provides 2D normalized image coordinates $(x, y)$ with pseudo-depth $z$. In Indian Sign Language, depth contact (touching the chin, forehead, or chest) distinguishes minimal pairs (e.g., `Father` on forehead vs `Mother` on chin). Using purely $(x, y)$ planar coordinates risks false positives in multi-angle camera feeds.
3. **Absence of Connectionist Temporal Classification (CTC):**
   - To decode unsegmented streams (both letters and glosses) without explicit frame-level boundary labels, a CTC loss layer or autoregressive decoder is essential. The current architecture only supports single-label sequence classification via cross-entropy loss.

---

## 6. Dataset Bottlenecks

1. **INCLUDE Dataset Limitations:**
   - Only isolated signs; no continuous sentences; no fingerspelling; no individual signer ID labels.
2. **Fingerspelling Dataset Text-Leakage Risk:**
   - The public ISL-FS dataset mined from *ISH News* has prominent on-screen English subtitles. Any vision model trained on raw video frames risks learning OCR instead of sign recognition. **Landmark extraction is the mandatory mitigation.**
3. **Dataset Fragmentation:**
   - Indian Sign Language datasets are fragmented across separate sources: INCLUDE (isolated signs, AI4Bharat), ISLAN (alphanumeric, Mendeley), ISL-FS (fingerspelling, HuggingFace), ISL-CSLTR (continuous sentences, Mendeley), and ISLTranslate (ACL). No single unified dataset covers all tasks.

---

## 7. Model Limitations

1. **Classification Head Scalability:**
   - The current classification head (`Linear(512, 25)`) cannot scale directly to open-domain vocabulary without retraining and memory explosion.
2. **Unidirectional History in Real-Time:**
   - The current model uses a *Bidirectional* LSTM, which requires the entire 64-frame sequence to be buffered before computing backward states. In live streaming, this introduces an inherent latency equal to the buffer window duration (~1.5–2.0 seconds).
3. **No Language Model Prior:**
   - Current predictions rely entirely on visual landmark probability without a language model (character n-gram or word lexicon) to constrain impossible combinations (e.g., predicting `Q` followed by `X` in fingerspelling).

---

## 8. Integration Risks

1. **Framework Thread Safety:**
   - MediaPipe Tasks C++ native backend requires explicit lifecycle handling (`recognizer.close()`) to avoid invalid handle exceptions on Windows during stream transitions.
2. **Browser-Side vs Server-Side Execution:**
   - Currently, video frames are transmitted via WebRTC to the Python backend for processing. For true low-latency mobile deployment, landmark extraction should eventually run client-side via MediaPipe JavaScript / WebAssembly.
3. **Modal Collision:**
   - If an alphabet recognizer, an isolated sign recognizer, and a continuous sentence recognizer run simultaneously on the same video stream without an intelligent mode switch or router, computational overhead will exceed real-time limits (>33ms/frame) on standard consumer hardware.

---

## 9. Evaluation Weaknesses

1. **No Out-of-Distribution (OOD) Test Harness:**
   - The current test suite does not evaluate performance under extreme camera angles, partial hand occlusions, low lighting, or signers wearing gloves/long sleeves.
2. **Absence of Word Error Rate (WER) and BLEU Metrics:**
   - Current evaluation uses Top-1 and Top-3 classification accuracy. Continuous signing and translation require sequence-level metrics: Character Error Rate (CER), Word Error Rate (WER), BLEU-4, and ROUGE-L.

---

## 10. Recommended Engineering Sequence

To reach the final complete ISL translator without compromising existing functionality, development must follow an incremental, hybrid modular sequence:

```
[Phase 1: 25-Class Isolated Sign Engine]  <--- COMPLETED & VERIFIED TODAY
                    │
                    ▼
[Phase 2: ISL Manual Alphabet (A–Z) & Static/Dynamic Gesture Engine]
                    │
                    ▼
[Phase 3: Continuous Fingerspelling Decoder & Proper Noun Assembly]
                    │
                    ▼
[Phase 4: Temporal Stream Segmentation & Coarticulation Boundary Detection]
                    │
                    ▼
[Phase 5: Continuous Gloss Sequence Transcription (CTC / Seq2Seq)]
                    │
                    ▼
[Phase 6: Neural Gloss-to-English Sentence Translation & Speech Output]
                    │
                    ▼
[Phase 7: Unified Multi-Modal Studio & Client-Side Acceleration]
```
