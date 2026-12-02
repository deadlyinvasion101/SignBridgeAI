# SignBridge AI — AI Capability Matrix

**Date:** 2026-11-22  
**Auditor:** Principal ML Engineer, Computer Vision Architect, ISL Systems Engineer  
**Scope:** Engineering Audit of Existing AI System & Capability Readiness  
**Evaluation Standard:** Factual repository code inspection, empirical checkpoint evaluation, and test verification.

---

## 1. Official Capability Status Definitions

* **COMPLETED AND VERIFIED:** Implementation exists in repository code, model weights exist, automated unit/integration tests pass, and empirical accuracy benchmarks reproduce against actual evaluation data.
* **COMPLETED BUT UNVERIFIED:** Full code pipeline exists, but weights, dataset, or empirical reproducibility cannot be independently verified.
* **PARTIALLY IMPLEMENTED:** Scaffold, heuristic rule layer, or partial pipeline exists, but key ML components (trained model, full vocabulary, or real-time feature adapter) are incomplete.
* **NOT IMPLEMENTED:** No dedicated model, training pipeline, dataset, or inference logic currently exists in the repository.
* **BLOCKED:** Implementation cannot proceed due to external missing assets, hardware limitations, or architectural prerequisites.

---

## 2. Core AI Capability Matrix

| Capability | Status | Actual Implementation | Empirical / Code Evidence | Missing Components | Dependencies |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **1. 25-Class Isolated Sign Recognition** | **COMPLETED AND VERIFIED** | PyTorch 2-layer BiLSTM ($H=256$) with Bahdanau additive attention ($A=128$) and LayerNorm over 64-frame resampled MediaPipe landmarks (108 dimensions). | Checkpoint `checkpoints/best.pt` ($2,530,801$ parameters); test script reproduced 93.68% Top-1 and 98.95% Top-3 on 95 held-out test clips (`logs/test_evaluation_report.json`). | None for pilot 25 vocabulary. Full 263-class INCLUDE vocabulary unextracted. | MediaPipe Tasks (`pose_landmarker_full.task`, `hand_landmarker.task`). |
| **2. English Alphabet Recognition (A–Z)** | **NOT IMPLEMENTED** | None. No character-level model, dataset, or classifier exists in the repository. The 25-class model only recognizes 25 whole-word signs. | Grepping codebase for `alphabet`/`letters` found zero character training scripts, weights, or manifests. | A–Z dataset (e.g. ISLAN / Mendeley), static handshape feature extractor, 26-class classification head, dynamic motion detector for 'J' and 'Z'. | Single/dual hand landmark extraction (21 pts per hand). |
| **3. Continuous Fingerspelling** | **NOT IMPLEMENTED** | None. No character sequence decoder, CTC loss head, or fingerspelling transition model exists. | Zero sequence-to-character models or CTC decoders present in `src/models/` or `src/inference/`. | Continuous fingerspelling dataset (ISL-FS), character CTC decoder, beam-search decoder, letter-duration debouncer. | A–Z character recognition feature representations. |
| **4. Recognition of Names & Unseen Nouns** | **NOT IMPLEMENTED** | None. Cannot decode out-of-vocabulary words or fingerspelled proper nouns. | No language model lexicon, word dictionary trie, or character-to-word assembler in `src/translation/`. | Word assembler, spell-checker / character-level language model, vocabulary trie, OOV proper noun buffer. | Continuous fingerspelling module. |
| **5. Continuous Sign Segmentation** | **NOT IMPLEMENTED** | None. Current temporal debouncer assumes isolated signs returning to neutral rest; cannot segment streaming multi-sign sentences. | `src/inference/debouncer.py` relies on return-to-rest cooldown (`neutral_cooldown_frames=10`) and fixed 40-frame window. | Boundary detection model (binary sign/transition classifier), sliding-window boundary detector, or CTC segmentation head. | Continuous signing dataset (e.g. ISL-CSLTR / ISLTranslate). |
| **6. Continuous Gloss Sequence Recognition** | **NOT IMPLEMENTED** | None. System outputs single confirmed isolated gloss tokens sequentially, but cannot perform sequence-to-sequence gloss transcription. | No CTC loss, Connectionist Temporal Classification, or Transformer encoder-decoder in `src/models/`. | Sequence-to-sequence model (Conformer / Transformer / BiLSTM-CTC), continuous sentence dataset with frame/gloss alignment. | Continuous sign segmentation, expanded gloss vocabulary. |
| **7. Gloss-to-English Sentence Translation** | **PARTIALLY IMPLEMENTED** | Rule-based grammatical heuristic engine (`src/translation/translator.py`) covering 25 isolated signs + optional Groq Cloud API LLM fallback. | Translates 2-word and 3-word combos (e.g. `WE ALRIGHT` -> `We are alright.`) offline. Cloud LLM requires external `GROQ_API_KEY`. | Local neural translation model (e.g. Seq2Seq / Marian / T5-small), grammatical coverage for continuous glosses, question/negation syntax. | Continuous gloss sequence recognition. |
| **8. Video Upload Processing** | **COMPLETED AND VERIFIED** | OpenCV decoding -> MediaPipe Holistic extraction -> 64-frame linear resampling -> BiLSTM forward pass -> Attention weight plot. | `src/inference/predict.py::process_video_file` tested with 3 built-in sample clips; automated tests passing in `test_upload_pipeline.py`. | Batch multi-video ingestion CLI. | PyTorch, OpenCV, MediaPipe. |
| **9. Live Webcam Recognition** | **COMPLETED AND VERIFIED** | WebRTC stream handler / OpenCV camera loop with 40-frame sliding buffer, 15-frame step interval, and 4-stage debouncer. | Verified in `test_webcam_processing.py` and `test_temporal_debouncer.py`; maintains 30 FPS camera feed with 42ms inference. | Native browser WebAssembly client (currently runs Python server-side). | WebRTC / OpenCV, MediaPipe Tasks, PyTorch. |
| **10. Optional Text-to-Speech (TTS) Output** | **PARTIALLY IMPLEMENTED** | UI trigger button present in `app/views/live_translate.py`; outputs Web Speech API JavaScript snippet or simple browser audio. | Verified frontend UI hook in `live_translate.py` and `tokens.py`. | Dedicated offline neural TTS engine (e.g., Piper / pyttsx3 fallback bundle) for fully air-gapped environments. | Verified English translated sentence. |

---

## 3. Summary Assessment

The existing SignBridge AI implementation is **a robust, high-performing isolated ISL recognition pilot (Phase 1)** with high test accuracy (93.68%) on 25 core classes, rigorous numerical parity between video and webcam preprocessing, and a complete UI. 

However, **it is currently an isolated-word recognition engine, not a continuous translator**. Alphabet recognition, fingerspelling, proper noun decoding, continuous stream segmentation, and continuous gloss recognition are **100% missing from the ML layer**. Translating continuous signing requires a structured, multi-milestone roadmap rather than ad-hoc script additions.
