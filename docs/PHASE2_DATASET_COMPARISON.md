# SignBridge AI — Phase 2 Dataset Comparison & Quality Ranking
## Multi-Criteria Decision Analysis of Candidate Indian Sign Language Alphanumeric Datasets

**Date:** 2026-11-22  
**Role:** Principal Computer Vision Research Engineer & ML Data Architect  
**Project:** SignBridge AI — Phase 2 (ISL Alphabet A–Z & Numerals 0–9)  

---

## 1. Evaluation Methodology & 15-Point Scoring Rubric

To prevent subjective selection bias, every candidate dataset is evaluated across **15 standardized engineering criteria**. Each criterion is scored on a scale from 1 (unacceptable/severely deficient) to 5 (optimal/exemplary), yielding a maximum possible score of **75 points**:

1. **ISL Label Correctness:** Alignment with official Indian Sign Language Research and Training Centre (ISLRTC) grammatical standards.
2. **Alphabet Coverage:** Completeness of English alphabet handshapes (A–Z).
3. **Numeral Coverage:** Completeness of numerical digits (0–9).
4. **Dynamic Letter Coverage:** Presence of genuine temporal video motion for inherently dynamic letters (J and Z).
5. **Unique Sample Count:** Verified count of distinct physical captures, free from duplicate inflation.
6. **Signer Diversity:** Number, age range, and physiological diversity of independent signers.
7. **Background Diversity:** Variety of lighting, room settings, and environmental backdrops.
8. **Camera Diversity:** Variety of sensors, resolutions, focal lengths, and capture devices.
9. **Overall Visual Quality:** Sharpness, exposure, absence of motion blur or severe compression artifacts.
10. **Duplicate / Leakage Risk:** Absence of identical, near-identical burst frames, or unannotated duplicate copies.
11. **Landmark Extraction Parity:** Reliability and keypoint tracking accuracy under MediaPipe Hand/Pose Landmarker.
12. **Data Accessibility:** Availability via direct, automated, or permanent academic repository downloads (DOI).
13. **License Clarity:** Unambiguous open-source licensing without conflicting legal caveats.
14. **Research Reproducibility:** Availability of official manifests, papers, and verifiable methodology.
15. **Real-World Webcam Suitability:** Probability of model generalizability when deployed to live browser/laptop webcams.

---

## 2. Comprehensive 15-Criteria Comparison Matrix

| # | Evaluation Criterion (Weight: 1–5) | Dataset A: ISLAN | Dataset B: Static 102k | Dataset C: Multimodal VIIT | Dataset D: Complex BG | Dataset E: Kaggle (Dumbre) |
| :- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **ISL Label Correctness** | **5 / 5** | 4 / 5 | 5 / 5 | 4 / 5 | 4 / 5 |
| 2 | **Alphabet Coverage (A–Z)** | **5 / 5** (Single + Double) | 5 / 5 | 5 / 5 | 3 / 5 (Partial) | 5 / 5 |
| 3 | **Numeral Coverage (0–9)** | **4 / 5** (1–10) | 5 / 5 (0–9) | 5 / 5 (0–9) | 3 / 5 (Partial) | 5 / 5 (0–9) |
| 4 | **Dynamic Letter Coverage (J, Z)** | **5 / 5** (12 MP4 videos) | 1 / 5 (Static freeze) | 1 / 5 (Static freeze) | 1 / 5 (Static) | 1 / 5 (Static burst) |
| 5 | **Unique Sample Count** | **4 / 5** (362 verified) | 4 / 5 (102k burst) | 4 / 5 (1,425 unique) | 2 / 5 (~300) | 2 / 5 (Single-burst) |
| 6 | **Signer Diversity** | **5 / 5** (6 explicit IDs) | 3 / 5 (Unannotated) | 3 / 5 (4 signers) | 3 / 5 (10 signers) | 1 / 5 (1 signer) |
| 7 | **Background Diversity** | **3 / 5** (Controlled plain) | 4 / 5 (Mixed indoor) | 3 / 5 (Plain white) | 5 / 5 (Complex/outdoors) | 2 / 5 (Single room) |
| 8 | **Camera Diversity** | **3 / 5** (Single HD camera) | 4 / 5 (Multiple setups) | 3 / 5 (Single webcam) | 2 / 5 (Custom webcam) | 2 / 5 (Single 720p) |
| 9 | **Overall Visual Quality** | **5 / 5** (1080p crisp) | 3 / 5 (Varied/compressed) | 4 / 5 (720p sharp) | 2 / 5 (Low-res 2013) | 3 / 5 (720p noisy) |
| 10 | **Duplicate / Leakage Risk** | **5 / 5** (Mirrors isolated) | 2 / 5 (High burst risk) | 3 / 5 (155 padded isolated) | 3 / 5 (Manual crops) | 1 / 5 (Severe burst) |
| 11 | **Landmark Extraction Parity** | **5 / 5** (Clean tracking) | 4 / 5 (Generally good) | 5 / 5 (Excellent RGB) | 2 / 5 (Segmentation fail)| 4 / 5 (Good) |
| 12 | **Data Accessibility** | **5 / 5** (Direct Mendeley API)| 4 / 5 (6.2 GB ZIP64) | 5 / 5 (Direct Mendeley API)| 1 / 5 (Not accessible) | 4 / 5 (Kaggle CLI) |
| 13 | **License Clarity** | **5 / 5** (Clean CC BY 4.0) | 1 / 5 (Conflicting clause) | 5 / 5 (Clean CC BY 4.0) | 1 / 5 (No license) | 4 / 5 (CC0 / Public) |
| 14 | **Research Reproducibility** | **5 / 5** (CSVs + DOI) | 3 / 5 (No per-signer CSV) | 5 / 5 (Manifests + DOI) | 1 / 5 (Unpublished data)| 2 / 5 (Unpublished proj) |
| 15 | **Real-World Webcam Suitability** | **4 / 5** (High geometry match) | 3 / 5 (Lacks dynamics) | 4 / 5 (Webcam captured) | 2 / 5 (Outdated sensor) | 2 / 5 (Overfit risk) |
| **TOTAL SCORE** | **Out of 75 Points** | **68 / 75 (90.7%)** | **50 / 75 (66.7%)** | **60 / 75 (80.0%)** | **35 / 75 (46.7%)** | **43 / 75 (57.3%)** |

---

## 3. Tiered Dataset Classification

Based on objective rubric scores, candidate datasets are classified into four distinct operational tiers:

```
+--------------------------------------------------------------------------------------------------+
|                                    DATASET TIER CLASSIFICATION                                   |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   [ TIER S: CORE FOUNDATIONAL DATASET ]                                                          |
|   * Dataset A: ISLAN (Mendeley rc349j45m5/1) — Score: 68/75                                      |
|     - Sole dataset providing genuine dynamic videos for J & Z.                                   |
|     - Clean separation of Single-Handed and Double-Handed ISL conventions.                       |
|     - Rigorous per-signer manifest enabling verifiable zero-leakage test partitioning.          |
|     - Unambiguous CC BY 4.0 license.                                                             |
|                                                                                                  |
|   [ TIER A: STRONG SUPPLEMENTARY DATASET ]                                                       |
|   * Dataset C: Multimodal ISL (Mendeley 2tj6c7pzfk/2) — Score: 60/75                            |
|     - High-resolution webcam captures of English alphabet (26) and numerals (10).                |
|     - 4 independent signers providing cross-dataset out-of-domain validation.                    |
|     - 155 padded duplicates cleanly identified and isolated via canonical manifest.              |
|                                                                                                  |
|   [ TIER B: RESEARCH & BENCHMARK REFERENCE ONLY ]                                                |
|   * Dataset B: Static ISL 102k (Mendeley 7tsw22y96w/1) — Score: 50/75                            |
|     - Massive sample count across diverse age demographics.                                      |
|     - DISQUALIFIED from Core: Lacks dynamic video for J/Z; unannotated signers;                  |
|       contains conflicting "research purposes only" legal clause.                               |
|   * Dataset E.4: Atharva Dumbre ISLRTC (Kaggle) — Score: 43/75                                   |
|     - Single-signer webcam burst captures; severe autocorrelation and overfitting risk.          |
|                                                                                                  |
|   [ TIER C: NOT RECOMMENDED / REJECTED ]                                                         |
|   * Dataset D: ISL Complex Background (Singha & Das, 2013) — Score: 35/75                        |
|     - Historically interesting early work, but dataset is proprietary, unhosted, and inaccessible.|
+--------------------------------------------------------------------------------------------------+
```

---

## 4. Scientific Justification for Tier S Designation (ISLAN)

1. **Linguistic Authenticity:** ISLAN is the only dataset that respects the dual nature of Indian Sign Language alphabets (recognizing both traditional BSL two-handed forms and modern single-handed forms).
2. **Motion Integrity:** By capturing genuine action-gesture MP4 videos for J and Z, ISLAN prevents the fundamental design flaw of static freeze-frame classification.
3. **Partition Reliability:** Because Signer IDs (`Signer_1` to `Signer_6`) are explicitly mapped in `Dataset_ISLAN_MultiSigner.csv`, we can guarantee that Signer 6 is held out as a true zero-shot test subject, eliminating training data leakage.
4. **Bandwidth & Compute Efficiency:** At 604 MB, the dataset extracts in seconds and fits entirely in memory on our NVIDIA RTX 4050 GPU workstation, avoiding the 6.2 GB ZIP64 storage overhead of Dataset B.
