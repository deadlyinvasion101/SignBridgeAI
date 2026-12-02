# SignBridge AI — Master Reconciled Project Roadmap

**Date:** 2026-11-23  
**Project:** SignBridge AI (Final-Year B.Tech CSE Capstone Project)  
**Target Goal:** End-to-End Indian Sign Language Recognition & Translation into Fluent English Text  
**Core Constraint:** Text-Only Output. Speech / Audio (TTS) is **STRICTLY OUT OF SCOPE**.  

---

## 1. Final Objective & Scope Definition

The ultimate objective of SignBridge AI is to bridge the communication gap between Deaf individuals using Indian Sign Language (ISL) and hearing individuals who read English.

### Architectural Reality Check:
Isolated sign recognition or static alphabet detection alone **does not constitute an ISL translator**. 
Conversational ISL comprises:
1. **Lexical Signs:** Standardized whole-word signs (e.g., `HELLO`, `THANK-YOU`, `HOSPITAL`).
2. **Fingerspelling:** Continuous handshape spelling used for proper nouns, names, addresses, and words lacking standard signs (e.g., spelling `S-H-I-V-A-M`).
3. **Continuous Signing Stream:** Natural, coarticulated signing without pauses between signs.
4. **Linguistic Translation:** Re-ordering ISL Topic-Comment / Subject-Object-Verb (SOV) structure into grammatically correct English Subject-Verb-Object (SVO) sentences with copula verbs (`is`, `are`) and articles (`a`, `the`).

---

## 2. Master Dependency Graph

```mermaid
flowchart TD
    subgraph Track1 ["Track 1: Foundation & UI Parity (Immediate)"]
        T1A["Step 1A: Phase 2 Upload Studio\n[VERIFIED COMPLETE]"]
        T1B["Step 1B: Phase 2 Model Evaluation Parity\n[IMMEDIATE NEXT TASK]"]
        T1C["Step 1C: Overview Page Synchronization\n[PENDING]"]
    end

    subgraph Track2 ["Track 2: Perception Robustness & Alphanumeric Retraining"]
        T2A["Step 2A: Canonical Palm-Vector Rotation\n(Invariance to Wrist Angle)"]
        T2B["Step 2B: Numeral Re-Balancing & Class 0 Strategy"]
        T2C["Step 2C: Coordinate Augmentation & Retraining\n(Target: >85% Unseen Signer Top-1)"]
    end

    subgraph Track3 ["Track 3: Continuous Fingerspelling & Name Decoder"]
        T3A["Step 3A: ISL-FS Dataset Acquisition & Landmark Preprocessing"]
        T3B["Step 3B: Temporal 1D-CNN + BiLSTM with CTC Loss"]
        T3C["Step 3C: Lexicon-Constrained Beam Search & Indian Name Assembler"]
    end

    subgraph Track4 ["Track 4: Continuous Sign Stream Segmentation"]
        T4A["Step 4A: Kinematic Velocity & Energy Filter\n(Rest-State vs Active Signing)"]
        T4B["Step 4B: Temporal Sliding Window & Proposal Generator"]
    end

    subgraph Track5 ["Track 5: Continuous Gloss Sequence Recognition"]
        T5A["Step 5A: Multi-Sign Continuous Dataset (ISL-CSLTR)"]
        T5B["Step 5B: Sequence-to-Sequence / Conformer Gloss Decoder"]
    end

    subgraph Track6 ["Track 6: Neural English Translation (Text-Only)"]
        T6A["Step 6A: Parallel ISL Gloss-English Corpus Alignment"]
        T6B["Step 6B: Offline Lightweight Seq2Seq Translation Model\n(Removes Cloud Groq Dependency)"]
    end

    subgraph Track7 ["Track 7: Unified Multi-Modal Studio & Capstone Delivery"]
        T7A["Step 7A: Dynamic Stream Router (Words + Fingerspelling)"]
        T7B["Step 7B: Comprehensive Real-World Benchmark & Defense Demo"]
    end

    T1A --> T1B --> T1C
    T1C --> T2A --> T2B --> T2C
    T2C --> T3A --> T3B --> T3C
    T1A --> T4A --> T4B
    T4B --> T5A --> T5B
    T3C --> T7A
    T5B --> T6A --> T6B --> T7A
    T7A --> T7B
```

---

## 3. Ordered Sequential Roadmap (Phase by Phase)

### Phase 1: Foundation & UI Parity (Current Stage)
* **Goal:** Complete UI and evaluation consistency across all 6 pages before advancing architecture.
* **Milestone 1.1 (Step 1A):** Dual-mode Video/Image Upload — **COMPLETE**.
* **Milestone 1.2 (Step 1B — IMMEDIATE BEST NEXT TASK):** Add Phase 2 to Model Evaluation page. Expose the verified 34-class AlphabetMLP metrics, 24-class confusion matrix, and training curves alongside Phase 1.
* **Milestone 1.3 (Step 1C):** Synchronize Overview page live metrics and capability launchers.

---

### Phase 2: Perception Robustness & Alphabet Generalization
* **Goal:** Close the 58.33% unseen-signer generalization gap on Phase 2 before assembling words.
* **Dependencies:** Phase 1 complete.
* **Milestone 2.1:** **Canonical Palm-Vector Normalization:** Rotate hand 3D coordinates so the wrist-to-middle-MCP vector is canonicalized to vertical ($+Y$) and palm normal faces camera ($+Z$). Eliminates variance caused by signer arm tilt.
* **Milestone 2.2:** **Data Augmentation:** Apply angular coordinate rotations ($\pm 15^\circ$), scale jittering ($0.85\times - 1.15\times$), and Gaussian landmark noise during training.
* **Milestone 2.3:** **Retraining:** Retrain `AlphabetMLP` on RTX 4050 GPU. Target: $>85\%$ Top-1 on held-out test Signer 6.
* **Milestone 2.4:** **Dynamic J & Z Overhaul:** Collect or augment dynamic trajectories to provide robust statistical evaluation beyond the current 2-video test set.

---

### Phase 3: Continuous Fingerspelling & Name Decoder
* **Goal:** Transcribe continuous fingerspelled names and terms (e.g. $S \to H \to I \to V \to A \to M \implies \textbf{"SHIVAM"}$) without requiring signers to pause and click buttons.
* **Dependencies:** Robust Phase 2 static handshape representations.
* **Technical Deliverables:**
  - Ingest continuous fingerspelling data (ISL-FS dataset).
  - Build a 1D Temporal CNN + BiLSTM sequence model trained with **Connectionist Temporal Classification (CTC) loss**.
  - Prefix Beam Search decoder with a character-level language model and Indian proper-noun lexicon.
  - Character buffer with automatic spelling correction.

---

### Phase 4: Continuous Sign Stream Segmentation
* **Goal:** Break unconstrained video streams into discrete sign gesture segments.
* **Dependencies:** Phase 1 108-D MediaPipe features.
* **Technical Deliverables:**
  - Optical flow and landmark velocity magnitude detectors to locate rest positions (hands in lap or at sides).
  - Temporal energy boundary detector to segment active gestures from inter-sign transitions.
  - Generates proposed candidate temporal windows for classification.

---

### Phase 5: Continuous Gloss Sequence Recognition
* **Goal:** Recognize sequences of signs in continuous signing (e.g., `WE` `GO` `HOSPITAL`).
* **Dependencies:** Phase 4 segmentation + Phase 1 vocabulary.
* **Technical Deliverables:**
  - Multi-sign dataset preprocessing (AI4Bharat INCLUDE / ISL-CSLTR continuous subsets).
  - Sequence-to-sequence gloss recognizer or continuous sliding window classifier.

---

### Phase 6: Neural Gloss-to-English Sentence Translation (Text-Only)
* **Goal:** Output fluent, grammatically correct English text from recognized glosses 100% locally.
* **Dependencies:** Phase 5 gloss outputs.
* **Technical Deliverables:**
  - Expand beyond current 10-rule offline heuristic in `src/translation/translator.py`.
  - Train a compact sequence-to-sequence translation model (e.g., quantized MarianMT or T5-small fine-tuned on ISL gloss-to-English pairs).
  - Eliminate the external cloud Groq API dependency for fully autonomous offline operation.
  - Strictly text output (no TTS / audio).

---

### Phase 7: Unified Multi-Modal Studio & Final Capstone Packaging
* **Goal:** Production-grade end-to-end integration for final B.Tech project presentation and defense.
* **Technical Deliverables:**
  - Dynamic Stream Router: Automatically routes fingerspelled streams to the CTC decoder and whole-body gestures to the sign segmenter.
  - Complete end-to-end latency benchmarks on local RTX 4050 GPU.
  - Project documentation, defense slides, and academic report.
