# SignBridge AI — Master Engineering Roadmap & Hybrid Development Plan

**Date:** 2026-11-22  
**Target Architecture:** Complete End-to-End Indian Sign Language Translation System  
**Hardware Baseline:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), 16 GB System RAM, Windows 11  

---

## 1. System Architecture Overview

```mermaid
flowchart TD
    subgraph Inputs ["Input Layer"]
        V1["Video File Upload (.MP4 / .MOV)"]
        V2["Live Webcam Stream (OpenCV / WebRTC)"]
    end

    subgraph Perception ["Perception & Feature Pipeline"]
        MP["MediaPipe Tasks Vision (Pose + Hands)"]
        NORM["Standardized Feature Engine (Body-Anchored Normalization)"]
        BUF["Temporal Sliding Window & Kinematic Buffer"]
    end

    subgraph DualDecoders ["Parallel Recognition Decoders"]
        SEG["Continuous Sign Segmentation (Velocity & Energy Filter)"]
        ALPHA["Manual Alphabet & Fingerspelling Decoder (A–Z / CTC)"]
        ISOL["Isolated Sign Classifier (BiLSTM + Attention)"]
    end

    subgraph NLP ["Linguistic Translation & Output"]
        GLOSS["Gloss Sequence Assembly & Debounce Filter"]
        TRANS["Gloss-to-English Sentence Translation (Linguistic Rules + LLM)"]
        TTS["Audio Speech Synthesis (Text-to-Speech)"]
        UI["Interactive Dashboard (Predictions, Top-3, Confidence Gauge)"]
    end

    V1 --> MP
    V2 --> MP
    MP --> NORM --> BUF
    BUF --> SEG
    SEG -->|Fingerspelling Stream| ALPHA
    SEG -->|Sign Gesture Stream| ISOL
    ALPHA --> GLOSS
    ISOL --> GLOSS
    GLOSS --> TRANS
    TRANS --> TTS
    TRANS --> UI
```

---

## 2. Hybrid Development Strategy: Parallel vs. Sequential Tasks

To maximize development velocity without breaking working models or corrupting evaluation results, the project divides into **decoupled parallel tracks** governed by strict **sequential integration gates**:

### 2.1 Safe Parallel Workstreams (Zero Cross-Dependencies)
These modules can be engineered, tested, and validated completely in parallel without touching the core model checkpoints:
1. **Track A — Interactive Web Application (`app/`):**
   * Build Streamlit dashboard supporting video file upload (`.mp4`, `.mov`) and local camera playback.
   * Add real-time UI components: predicted gloss display, confidence gauge, Top-3 candidate ranking, recognition history table.
2. **Track B — Manual Alphabet (A–Z) Dataset Preparation (`datasets/alphabet/`):**
   * Download and partition the lightweight ISLAN dataset (Mendeley CC BY 4.0).
   * Separate static letter handshapes (A–I, K–Y) from dynamic motion letters ('J' and 'Z').
3. **Track C — Linguistic Translation Expansion (`src/translation/`):**
   * Expand grammar rules in `translator.py` to handle negation (`NOT`, `NEVER`), wh-questions (`WHAT`, `WHERE`, `WHO`), numbers (1–10), and tense markers (`YESTERDAY`, `TOMORROW`).
   * Add local offline unit tests in `test_translation.py`.
4. **Track D — Audio Speech Synthesis (`src/audio/`):**
   * Implement an offline Text-to-Speech module (`pyttsx3` or browser Web Speech API) to speak the translated English sentence aloud.

### 2.2 Sequential Critical Path (Strict Pre-requisites Required)
These tasks MUST follow a strict sequential order because downstream models depend on upstream tensor contracts:

```
[Gate 1: Standardized Normalization Contract]
       │
       ▼
[Gate 2: Alphabet Classifier & Static Handshape Head]
       │
       ▼
[Gate 3: Continuous Fingerspelling Decoder (CTC Loss)]
       │
       ▼
[Gate 4: Continuous Sign Stream Segmenter (Boundary Detection)]
       │
       ▼
[Gate 5: End-to-End Pipeline Integration in Web App]
```

---

## 3. Ordered Implementation Phases

### Phase 1 — Hardening & Interactive Web Application (IMMEDIATE)
* **Goal:** Turn the verified 93.68% isolated pilot checkpoint into an interactive, user-facing application supporting both file uploads and webcam streaming.
* **Deliverables:**
  * `SignBridgeAI/app/app.py`: Streamlit-based web dashboard.
  * File uploader supporting `.mp4` and `.mov` with playback and real-time bounding box / HUD overlay.
  * Temporal hysteresis / debouncing filter in `predict.py` to eliminate flickering between frames.
  * Integration of `translator.py` into the live HUD to display full English sentences alongside gloss labels.
* **Testing Gate:** Unit test verifying video file processing and prediction consistency on test set videos.

---

### Phase 2 — Manual Alphabet (A–Z) & Fingerspelling Engine
* **Goal:** Enable the recognition of spelled English words and previously unseen proper nouns / names.
* **Deliverables:**
  * Ingest ISLAN alphanumeric dataset (36 classes: A–Z, 0–9).
  * Build a 2D CNN / MLP character classification head for static letters (A, B, C...).
  * Build a trajectory tracker for dynamic letters ('J' and 'Z').
  * Implement a character buffer that concatenates letters into words and checks an English dictionary for spelling correction.
* **Testing Gate:** Character error rate (CER) $\le 8\%$ on held-out ISLAN alphabet test split.

---

### Phase 3 — Continuous Sign Stream Segmentation & Coarticulation
* **Goal:** Transition from pre-trimmed isolated video clips to uninterrupted, continuous sign language streams.
* **Deliverables:**
  * Optical flow / landmark velocity detector to identify rest positions (start and end boundaries of gestures).
  * Sliding window aggregator with threshold-based sign proposal.
  * Connectionist Temporal Classification (CTC) loss for decoding sequences without manual boundary alignment.
* **Testing Gate:** Precision and recall on gesture boundary detection $\ge 85\%$ on continuous dataset (ISL-CSLTR).

---

### Phase 4 — Large-Scale Vocabulary Expansion
* **Goal:** Scale from 25 pilot signs to 100+ daily operational words.
* **Deliverables:**
  * Ingest remaining categories from the INCLUDE dataset (transportation, numbers, calendar, verbs).
  * Feature extraction using the multi-worker pipeline (`extract_landmarks.py`).
  * Train updated BiLSTM-Attention model on RTX 4050 GPU.
* **Testing Gate:** Top-1 accuracy $\ge 90\%$ on 100-class held-out test partition.

---

### Phase 5 — Full Continuous Translation & Text-to-Speech Output
* **Goal:** Output grammatically natural spoken English from continuous signing.
* **Deliverables:**
  * Sequence-to-sequence translation (ISLTranslate or expanded linguistic rules).
  * Offline Text-to-Speech synthesis.
  * Final system packaging, documentation, and viva defense demonstration materials.
