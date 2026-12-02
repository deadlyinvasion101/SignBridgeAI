# SignBridge AI — Master AI Development Roadmap
## Hybrid Modular Engineering Strategy for Full Indian Sign Language Translation

**Date:** 2026-11-22  
**Architect:** Principal ML Engineer, Computer Vision Architect, ISL Systems Engineer  
**Status:** Approved for Implementation Planning  
**Strategy:** Hybrid Modular Architecture (Isolated Whole-Word + Manual Alphabet + Fingerspelling CTC + Continuous Stream Segmentation + Neural Translation)

---

## 1. Architectural Strategy & Phasing Principles

To transition SignBridge AI from an isolated 25-sign pilot into a **complete Indian Sign Language translator**, we employ a **hybrid modular engineering strategy**:

1. **Modular Independence:** Each capability (whole-word recognition, manual alphabet, continuous fingerspelling, sign segmentation, and English translation) is developed and tested as an independent, decoupled module before integration into the unified studio.
2. **Shared Feature Foundation:** All modules share a unified, standardized MediaPipe landmark representation (108 dimensions for whole-body, or 42/84 dimensions for dual-hand fingerspelling), preventing duplicate feature extraction in the video loop.
3. **No Retroactive Degradation:** The verified 25-class isolated recognition checkpoint (`checkpoints/best.pt`, 93.68% accuracy) and existing application shell remain operational at all stages.
4. **Strict Dataset Hygiene:** Landmark-only representations are enforced across all video sources, eliminating catastrophic text/caption leakage from broadcast datasets (e.g., ISH News).

---

## 2. Master Roadmap & Dependency Graph

```mermaid
flowchart TD
    M1["Phase 1: Isolated ISL Pilot (25 Classes)\n[COMPLETED & VERIFIED]"]
    
    M2["Phase 2: ISL Manual Alphabet (A–Z) & Numeral (0–9) Engine\n- Single & Two-Handed Handshape Classification\n- Static Handshapes + Dynamic 'J' & 'Z' Motion"]
    
    M3["Phase 3: Continuous Fingerspelling Decoder\n- Temporal Sequence Modeling\n- CTC Character Loss & Beam Search\n- Out-of-Vocabulary Word & Name Assembly"]
    
    M4["Phase 4: Continuous Sign Stream Segmentation\n- Boundary Detection (Active Signing vs Transition)\n- Coarticulation & Rest-State Modeling"]
    
    M5["Phase 5: Continuous Gloss Sequence Recognition\n- Sequence-to-Sequence / Conformer-CTC\n- Full Sentence Gloss Alignment"]
    
    M6["Phase 6: Neural Gloss-to-English Sentence Translation\n- Sequence-to-Sequence NLP (Marian / T5-small)\n- ISL SOV to English SVO Reordering & Copula Insertion\n- Offline Neural Text-to-Speech (TTS)"]
    
    M7["Phase 7: Unified Multi-Modal Studio & Client-Side Edge Inference\n- Dynamic Stream Router (Alphabet vs Word vs Sentence)\n- WebAssembly / ONNX Runtime Acceleration"]

    M1 --> M2
    M2 --> M3
    M1 --> M4
    M3 --> M5
    M4 --> M5
    M5 --> M6
    M6 --> M7
    M3 --> M7
```

---

## 3. Detailed Milestone Specifications

### Milestone 1: Isolated ISL Word Pilot (25 Signs)
* **Status:** **COMPLETED AND VERIFIED**
* **Scope:** 25 core lexical signs from INCLUDE dataset across 5 functional categories (greetings, pronouns, family, adjectives, places).
* **Architecture:** MediaPipe Tasks -> Min-Max Normalization -> 64-Frame Resampling -> BiLSTM + Bahdanau Additive Attention -> Linear Head (25 classes).
* **Key Artifacts:** `checkpoints/best.pt` (2.53M params), `src/inference/debouncer.py`, `app/views/`.
* **Verified Benchmark:** Top-1: 93.68%, Top-3: 98.95% on 95 held-out videos.

---

### Milestone 2: ISL Manual Alphabet (A–Z) & Numeral Engine
* **Status:** **PENDING (RECOMMENDED NEXT TASK)**
* **Objective:** Enable recognition of all 26 English letters (A–Z) in Indian Sign Language (both single-handed and two-handed conventions) and digits (0–9).
* **Prerequisites & Dependencies:** Shared MediaPipe hand feature pipeline (`src/features/landmarks.py`).
* **Technical Strategy:**
  - Ingest the open-source **ISLAN (Indian Sign Language Alphanumeric)** dataset (Mendeley Data, CC BY 4.0, 700 images, 24 videos).
  - Extract localized 42-dimensional hand landmark vectors (21 points left + 21 points right, normalized to wrist center and palm scale).
  - Develop a hybrid classifier:
    1. **Static Character Head:** Lightweight MLP / ResNet-1D / Random Forest for the 24 static letters (`A–I`, `K–Y`).
    2. **Dynamic Character Head:** Short 16-frame BiLSTM / 1D-CNN for dynamic motion letters (**'J'** and **'Z'**).
* **Deliverables:**
  - `src/alphabet/dataset.py`: Manifest and landmark loader for ISLAN.
  - `src/alphabet/model.py`: Static + dynamic character classification architecture.
  - `src/alphabet/train.py`: Training script with coordinate data augmentation.
  - `checkpoints/alphabet_best.pt`: Trained alphabet weights.
  - `tests/test_alphabet_recognition.py`: Automated unit test suite.
* **Dataset Requirements:** ISLAN (Mendeley Data, DOI `10.17632/rc349j45m5.1`).
* **Evaluation Metrics:** Top-1 Character Accuracy ($\ge 95\%$), Top-3 Accuracy ($\ge 98\%$), Per-Character Confusion Matrix.
* **Estimated Difficulty:** Moderate (2–3 engineering days).
* **Risk Level:** **LOW** (Isolated classification task with clean public dataset; does not disrupt existing whole-word model).

---

### Milestone 3: Continuous Fingerspelling & Name Decoder
* **Status:** **PENDING**
* **Objective:** Decode continuous letter streams to transcribe fingerspelled proper nouns, personal names, acronyms, and out-of-vocabulary words (e.g., $S \to H \to I \to V \to A \to M \to \text{"SHIVAM"}$).
* **Prerequisites & Dependencies:** Milestone 2 (Alphabet feature representations and static handshape embeddings).
* **Technical Strategy:**
  - Ingest **ISL-FS** dataset manifests (HuggingFace, Devraj et al., 1,308 manual segments + 11.7k mined clips).
  - Enforce landmark extraction to bypass on-screen open captions (eliminating text leakage).
  - Architecture: 1D Temporal CNN + BiLSTM with **Connectionist Temporal Classification (CTC) loss**.
  - Decoding: Prefix Beam Search decoder with a character-level 4-gram language model and an Indian proper-noun lexicon dictionary.
* **Deliverables:**
  - `src/fingerspelling/model.py`: CTC sequence decoder.
  - `src/fingerspelling/beam_search.py`: Lexicon-constrained beam search decoder.
  - `src/fingerspelling/name_assembler.py`: Buffer for assembling characters into named words.
  - `checkpoints/fingerspelling_ctc.pt`: Trained CTC checkpoint.
* **Evaluation Metrics:** Character Error Rate (CER $\le 10\%$), Word Error Rate (WER $\le 18\%$).
* **Estimated Difficulty:** High (3–5 engineering days).
* **Risk Level:** **MEDIUM** (Requires CTC loss alignment, letter duration handling, and text-leakage validation).

---

### Milestone 4: Continuous Sign Stream Segmentation & Boundary Detection
* **Status:** **PENDING**
* **Objective:** Automatically segment a continuous, unsegmented video stream into discrete sign gesture intervals and transitional movements without requiring signers to return to a rest position.
* **Prerequisites & Dependencies:** Milestone 1 (Shared feature extractor).
* **Technical Strategy:**
  - Temporal boundary detector: Binary movement classifier (Sign vs Transition vs Rest) using kinematic landmark velocity and acceleration features (wrist speed, finger curvature delta).
  - Sliding-window adaptive peak detector to emit proposal windows for downstream gloss classifiers.
* **Deliverables:**
  - `src/segmentation/boundary_detector.py`: Velocity and kinematic segmentation engine.
  - `src/segmentation/window_proposer.py`: Adaptive proposal generator.
* **Dataset Requirements:** ISL-CSLTR (Mendeley, 700 videos) or iSign continuous clips with frame boundary annotations.
* **Evaluation Metrics:** Temporal IoU (Intersection over Union $\ge 0.70$), Boundary F1-Score ($\ge 0.85$).
* **Estimated Difficulty:** High (4–5 engineering days).
* **Risk Level:** **MEDIUM-HIGH** (Coarticulation in continuous ISL causes sign boundaries to blur significantly).

---

### Milestone 5: Continuous Gloss Sequence Recognition
* **Status:** **PENDING**
* **Objective:** Transcribe full continuous sign language videos into sequential gloss representations (e.g., `["I", "TEACHER", "SCHOOL", "GO"]`).
* **Prerequisites & Dependencies:** Milestone 3 (CTC sequence modeling) and Milestone 4 (Temporal segmentation).
* **Technical Strategy:**
  - Conformer or BiLSTM-CTC network trained on sentence-level sign language video datasets.
  - Multi-task learning: Jointly predict sign glosses and fingerspelling character spans.
* **Dataset Requirements:** ISLTranslate (31,222 sentence pairs) or ISL-CSLTR (700 videos).
* **Evaluation Metrics:** Gloss Error Rate (GER $\le 20\%$), Sequence Top-1 Accuracy.
* **Estimated Difficulty:** Very High (5–7 engineering days).
* **Risk Level:** **HIGH** (Substantial dataset size, requires GPU memory optimization and pre-extracted features).

---

### Milestone 6: Neural Gloss-to-English Sentence Translation & Speech Output
* **Status:** **PENDING**
* **Objective:** Translate recognized ISL gloss sequences (Subject-Object-Verb, copula-omitted) into natural, grammatically correct English sentences (Subject-Verb-Object, articles, prepositions) with local speech synthesis.
* **Prerequisites & Dependencies:** Milestone 5 (Gloss sequence output).
* **Technical Strategy:**
  - Lightweight local neural Seq2Seq translator: Fine-tuned T5-small or MarianMT model mapping ISL glosses to English text.
  - High-performance offline TTS: Integration of lightweight neural speech synthesis (Piper TTS or system SAPI5/AVSpeechSynthesizer fallback).
* **Deliverables:**
  - `src/translation/neural_translator.py`: PyTorch/ONNX Seq2Seq translation engine.
  - `src/translation/tts.py`: Offline text-to-speech engine.
* **Evaluation Metrics:** BLEU-4 score ($\ge 35.0$), ROUGE-L ($\ge 40.0$), Translation Latency ($< 150$ms).
* **Estimated Difficulty:** Moderate-High (3–4 engineering days).
* **Risk Level:** **LOW-MEDIUM** (Well-established text-to-text NLP domain; local small models easily run on CPU/RTX 4050).

---

### Milestone 7: Unified Multi-Modal Studio & Client-Side Edge Inference
* **Status:** **PENDING**
* **Objective:** Unify all trained models under an intelligent stream router in the Streamlit application shell and optimize for low-latency client-side inference.
* **Prerequisites & Dependencies:** Milestones 1 through 6.
* **Technical Strategy:**
  - Multi-Modal Router: Classifies incoming video into Mode 1 (Whole Sign), Mode 2 (Fingerspelling Name), or Mode 3 (Continuous Sentence).
  - Export all model components to ONNX Runtime / TensorRT.
* **Deliverables:**
  - Streamlit UI multi-mode workspace update.
  - Full end-to-end integration test harness.
* **Evaluation Metrics:** End-to-end pipeline latency ($< 70$ms per frame), system memory ($< 1.0$ GB).
* **Estimated Difficulty:** Moderate (2–3 engineering days).
* **Risk Level:** **LOW** (Integration of verified modular blocks).

---

## 4. Engineering Risk and Bottleneck Register

| Risk / Bottleneck | Impact | Probability | Mitigation Strategy |
| :--- | :---: | :---: | :--- |
| **Fingerspelling Subtitle Leakage** | Critical | High | Strictly train on MediaPipe landmark coordinate representations ($B, T, 108$); never train raw pixels on captioned broadcast video. |
| **Continuous Coarticulation Ambiguity** | High | High | Use CTC loss with blank token decoding, avoiding brittle hard frame-level boundaries. |
| **GPU Memory Exhaustion (RTX 4050 6GB)** | Medium | Medium | Pre-extract and cache normalized MediaPipe landmarks to disk as `.npy` arrays; never load raw 1080p video batches into VRAM. |
| **Signer Identity Leakage in Evaluation** | High | Medium | Strictly partition evaluation datasets by signer identity where metadata permits, ensuring zero-shot signer testing. |
| **Real-Time Stream Latency** | High | Low | Decouple landmark feature extraction (running at camera FPS) from temporal inference (running every $k$ frames in a background thread). |
