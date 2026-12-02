# SignBridge AI — Continuous ISL-to-English Translation Report

**Date:** 2026-11-24  
**Focus:** Continuous Indian Sign Language (ISL) Video/Pose $\rightarrow$ Meaningful English Sentences  
**Hardware Profile:** NVIDIA GeForce RTX 4050 (6GB VRAM) | 16 GB System RAM | CUDA 12.4  

---

## 1. Dataset Selection & Access Forensic Audit

### Primary Benchmark: iSign & ISLTranslate
* **Origin & Academic References:**
  * *iSign: A Benchmark for Indian Sign Language Processing* (Joshi et al., Findings of ACL 2024, [ACL 2024.findings-acl.643](https://aclanthology.org/2024.findings-acl.643/))
  * *ISLTranslate: Dataset for Translating Indian Sign Language* (Joshi, Agrawal & Modi, Findings of ACL 2023, [ACL 2023.findings-acl.665](https://aclanthology.org/2023.findings-acl.665/))
* **Repository Access:**
  * While the raw video archive on Hugging Face (`Exploration-Lab/iSign`) is gated (`401 Unauthorized` without user HF authentication agreement), the complete benchmark annotations and MediaPipe Holistic pose sequences are publicly distributed under CC BY-NC 4.0 via the harmonized benchmark repository [`pedroodb/glosl-isl`](https://huggingface.co/datasets/pedroodb/glosl-isl).
  * Total benchmark scale: **126,846 continuous sentence pairs** (269 hours) spanning 6,057 unique source video broadcasts.

---

## 2. Storage Utilization & Controlled Downloader

* **User Storage Budget:** 50–100 GB.
* **Controlled Downloader Architecture (`SignBridgeAI/src/continuous_translation/downloader.py`):**
  * Implemented with safety budget capping (`--storage_budget_gb`, default 25.0 GB).
  * Multithreaded chunk downloader (`ThreadPoolExecutor` with 12 parallel threads, retry backoff, and local resume checks).
* **Downloaded Curated Subset:**
  * **Total Samples:** 437 continuous ISL sentence clips.
  * **Storage Footprint:** **805.75 MB** on disk (`datasets/continuous_isl/poses/`).
  * Remaining drive headroom: **>183 GB free** on drive C:.

---

## 3. Leakage-Free Train / Validation / Test Splitting

* **Strict Requirement:** Never randomly split sentence clips from the same original source video across different splits.
* **Implementation:**
  * Slices are grouped strictly by source broadcast ID (`video_ref`).
  * All sentence clips derived from a given source broadcast remain together in one partition.
* **Split Breakdown:**
  * **Train Set:** 335 samples (across 16 source video clusters)
  * **Dev / Validation Set:** 44 samples (across 3 source video clusters)
  * **Test Set:** 58 samples (across 3 source video clusters)
* **Overlap Check:**
  $$\text{Train} \cap \text{Dev} = \emptyset, \quad \text{Train} \cap \text{Test} = \emptyset, \quad \text{Dev} \cap \text{Test} = \emptyset$$
  **Zero cross-split video leakage.**

---

## 4. Tracking Scope Compliance

* **Included Components:**
  1. Upper-body pose: 9 landmarks (Nose 0, Shoulders 11/12, Elbows 13/14, Wrists 15/16, Hips 23/24) $\times$ 3 coords = 27 features.
  2. Left Hand: 21 landmarks $\times$ 3 coords = 63 features.
  3. Right Hand: 21 landmarks $\times$ 3 coords = 63 features.
  4. Spatial Coordinates Total: $27 + 63 + 63 = 153$ features.
  5. First-order temporal motion deltas: $\Delta(t) = P(t) - P(t-1) = 153$ features.
  6. **Combined Input Dimension:** $153 + 153 = \mathbf{306}$ **features per frame**.
* **Strict Facial Exclusion:**
  * MediaPipe Face Mesh landmarks 33 through 500 (468 points) are **completely dropped / sliced out**. No facial tracking or emotion classification is performed.

---

## 5. Model Preservation & Isolation

* **Existing Models Preserved:**
  * Phase 1 Isolated Word Signs: `checkpoints/best.pt` (BiLSTM + Attention, 25 classes) — **Untouched & Fully Verified**.
  * Phase 2 Alphabet & Numerals: `checkpoints/best_alphabet_mlp.pt` (`AlphabetMLP`) — **Untouched & Fully Verified**.
* Both existing pipelines continue running without modification to weights, architectures, or feature definitions.

---

## 6. Continuous Neural Architecture & Training

* **Architecture (`ContinuousSignToEnglishModel`):**
  * **Encoder:** Linear input projection $\rightarrow$ 1D Temporal Convolution (kernel size 3) $\rightarrow$ 2-layer Bidirectional GRU ($2 \times 256$ hidden units).
  * **Attention:** Bahdanau additive cross-attention ($e_{t, i} = v^T \tanh(W_s s_t + W_h h_i)$).
  * **Decoder:** Autoregressive GRU decoder with teacher forcing decaying linearly (0.76 $\rightarrow$ 0.20) during training.
  * **Vocabulary:** 1,216 English tokens (`continuous_translation_vocab.json`).
* **Hardware & Runtime Optimization:**
  * Executed on **NVIDIA RTX 4050 6GB Laptop GPU** using PyTorch AMP (`torch.amp.autocast("cuda")`).
  * 15 epochs trained in **24.3 seconds**.
  * Best validation loss: `6.2944`.
  * Checkpoint saved to `checkpoints/continuous_translation_best.pt`.

---

## 7. Measured Benchmark Evaluation (Held-Out Test Split)

Metrics computed on 58 unseen test samples using `sacrebleu` and `rouge-score`:

| Metric | Measured Score | Evaluation Scope |
| :--- | :---: | :--- |
| **BLEU-1** | **17.24** | Unigram token alignment against gold references |
| **BLEU-2** | **0.86** | Bigram sequence alignment |
| **BLEU-4** | **0.00** | Strict 4-gram exact sentence match |
| **ROUGE-L** | **7.36** | Longest Common Subsequence F-measure |
| **chrF** | **1.62** | Character n-gram F-score |
| **Sample Count** | **58** | Held-out test clips |

> [!IMPORTANT]
> **Academic Benchmark vs. Real-World Webcam Distinction**:
> These benchmark scores reflect initial sequence-to-sequence translation on a 437-sample pilot subset from the iSign / ISLTranslate corpus under broadcast camera framing. Real-world live webcam translation accuracy on novel signers will differ based on ambient illumination, camera angle, and signer regional dialect.

---

## 8. Summary of Components Implemented

1. `SignBridgeAI/src/continuous_translation/config.py`: Architecture & storage configuration.
2. `SignBridgeAI/src/continuous_translation/downloader.py`: Controlled, leakage-free iSign downloader with budget limits.
3. `SignBridgeAI/src/continuous_translation/feature_extractor.py`: Upper-body + hands feature extractor (facial mesh excluded).
4. `SignBridgeAI/src/continuous_translation/dataset.py`: WordLevelTokenizer, ContinuousSignDataset, and temporal collator.
5. `SignBridgeAI/src/continuous_translation/model.py`: Temporal Conv1D + BiGRU + Bahdanau Attention + Autoregressive Decoder.
6. `SignBridgeAI/src/continuous_translation/train.py`: RTX 4050 GPU mixed precision training loop.
7. `SignBridgeAI/src/continuous_translation/evaluate.py`: SacreBLEU, ROUGE-L, and chrF evaluator.
8. `SignBridgeAI/src/continuous_translation/predict.py`: ContinuousSignTranslator inference interface.
9. `SignBridgeAI/scripts/train_continuous_translation.py`: Full execution script with CLI flags.
10. `SignBridgeAI/tests/test_continuous_translation.py`: 7 unit/integration tests (all passing).
