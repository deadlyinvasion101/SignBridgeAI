# SignBridge AI — Phase 2 Dataset Preparation Report
## Ingestion, Verification, Class Distribution & Partitioning for ISL Alphabet (A–Z) & Numerals (0–9)

**Date:** 2026-11-22  
**Engineer:** Senior Computer Vision Engineer & Indian Sign Language Dataset Engineer  
**Milestone:** Phase 2, Step 1 — ISL Alphabet & Numeral Dataset Acquisition  
**Target Milestone:** Phase 2, Step 2 — ISL Alphabet & Numeral Feature Extraction Pipeline  

---

## 1. Overview & Verification Status

In accordance with Phase 2, Step 1 objectives for SignBridge AI, candidate Indian Sign Language (ISL) datasets for English alphabet recognition (A–Z) and numeral recognition (0–9) were acquired, forensically audited, and structured into a production dataset registry.

### Summary Metrics:
* **Canonical Manifest Generated:** `SignBridgeAI/datasets/metadata/phase2_alphabet_manifest.csv` (**1,942 records**).
* **Summary Metadata Generated:** `SignBridgeAI/datasets/metadata/phase2_dataset_summary.json`.
* **Primary Dataset (ISLAN):** 362 unique samples (350 static images + 12 dynamic MP4 videos) across 6 discrete signers.
* **Supplementary Dataset (Multimodal VIIT):** 1,580 entries (1,425 unique captures + 155 padded duplicate copies) across 4 participants.
* **Zero Data Leakage:** Signer-independent partitioning verified and enforced in metadata.
* **Model Integrity:** Phase 1 models (`best.pt`, `bilstm_best.pt`) and the 25-class lexical dataset remain 100% untouched.

---

## 2. Ingested Datasets & Storage Layout

### 2.1 File System Topology
All Phase 2 dataset metadata and raw assets are strictly isolated from Phase 1 lexical sign assets:

```
SignBridgeAI/
  ├── datasets/
  │   ├── metadata/
  │   │   ├── phase2_alphabet_manifest.csv        <-- Canonical manifest (1,942 entries)
  │   │   ├── phase2_dataset_summary.json         <-- Machine-readable JSON summary
  │   │   └── manifest.csv                        <-- Phase 1 lexical manifest (untouched)
  │   └── raw/
  │       └── phase2_alphabet/
  │           ├── islan/                          <-- Dataset A (Primary)
  │           │   ├── Dataset_ISLAN_Alphabet_Single_Handed.csv
  │           │   ├── Dataset_ISLAN_Alphabet_Double_Handed.csv
  │           │   ├── Dataset_ISLAN_Numeric.csv
  │           │   └── Dataset_ISLAN_MultiSigner.csv
  │           └── supplementary/                  <-- Dataset C (Multimodal)
  │               ├── class_summary.csv
  │               ├── manifest.csv
  │               ├── README.md
  │               └── build_progress.log
```

---

## 3. Dataset A (ISLAN) Forensic Breakdown

### 3.1 Provenance & Legal Verification
* **Source:** Mendeley Data (Elsevier)
* **DOI:** `10.17632/rc349j45m5.1`
* **Direct Zip API:** `https://data.mendeley.com/public-api/zip/rc349j45m5/download/1`
* **Compressed Archive Size:** 633,713,021 bytes (604.36 MB)
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **Attribution Requirement:** "Dataset on Indian Sign Language (ISLAN) for Alphabets and Numbers", R. Elakkiya et al., Mendeley Data, 2021.

### 3.2 The "700 Images / 24 Videos vs. 350 Images / 12 Videos" Discrepancy Resolved
Forensic audit of the internal zip structure revealed:
1. `Alphabets.zip` + `Numbers.zip` organize files by class name (e.g., `Single/a/`, `Double/A/`, `Numbers/1/`).
2. `Multi-Signers.zip` organizes the identical files by signer folder (e.g., `Signer_1/`, `Signer_2/` ... `Signer_6/`).
3. **Every single physical capture was duplicated across both sub-archives**, explaining why the landing page lists 700 images and 24 videos, but 350 unique images and 12 unique videos.
4. **Resolution:** SignBridge AI's canonical manifest indexes only the **362 unique physical captures**, discarding mirror copies.

### 3.3 Sample Inventory
| Category | Classes | Signers / Repetitions | Media Type | Unique Samples |
| :--- | :---: | :---: | :---: | :---: |
| **Single-Handed Alphabet** | 26 (A–Z) | 6 signers (`Signer_1`–`Signer_6`) | JPEG Images (`a1.jpg`–`z6.jpg`) | **156** |
| **Double-Handed Alphabet (Static)** | 24 (A–I, K–Y) | 6 signers (`Signer_1`–`Signer_6`) | JPEG Images (`A1.jpg`–`Y6.jpg`) | **144** |
| **Double-Handed Alphabet (Dynamic)** | 2 (J & Z) | 6 signers (`Signer_1`–`Signer_6`) | MP4 Videos (`J1.mp4`–`z6.mp4`) | **12** |
| **Numerals** | 10 (1–10) | 5 repetitions per numeral | JPEG Images (`11.jpg`–`105.jpg`) | **50** |
| **TOTAL UNIQUE ISLAN SAMPLES** | **62 classes** | **6 signers** | **Images + Videos** | **362** |

### 3.4 Dynamic Letters: J and Z
* **Letter J:**
  - Traced as a downward motion hooking upward.
  - 6 distinct MP4 videos across Signers 1 to 6 (`J1.mp4`, `J2.mp4`, `J3.mp4`, `J4.mp4`, `J5.mp4`, `J6.mp4`).
* **Letter Z:**
  - Traced as a horizontal stroke, diagonal cut, horizontal base stroke.
  - 6 distinct MP4 videos across Signers 1 to 6 (`z1.mp4`, `z2.mp4`, `z3.mp4`, `z4.mp4`, `z5.mp4`, `z6.mp4`).

### 3.5 Signer-Independent Split Strategy
In strict compliance with machine learning best practices, data from any single signer is strictly confined to a single partition:
* **Train Split (68.5%):** Signers 1, 2, 3, 4 $\rightarrow$ **248 samples**
* **Validation Split (17.1%):** Signer 5 $\rightarrow$ **62 samples**
* **Held-Out Test Split (14.4%):** Signer 6 $\rightarrow$ **52 samples**
* **Leakage Guarantee:** Zero visual or feature leakage. Test accuracy measures true zero-shot signer generalization.

---

## 4. Dataset C (Multimodal VIIT) Forensic Breakdown

### 4.1 Provenance & Legal Verification
* **Source:** Mendeley Data (Elsevier)
* **DOI:** `10.17632/2tj6c7pzfk.2`
* **Direct Zip API:** `https://data.mendeley.com/public-api/zip/2tj6c7pzfk/download/2`
* **Compressed Archive Size:** 1,289,195,960 bytes (1.20 GB)
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

### 4.2 Class Distribution & Languages
Dataset C captures 79 classes across 3 modalities (`RGB/`, `Pose Extracted/`, `Skin Segmented/`):
* **English Alphabet:** 26 classes $\times$ 20 slots = **520 records**
* **Numerals (0–9):** 10 classes $\times$ 20 slots = **200 records**
* **Marathi Alphabet:** 43 classes $\times$ 20 slots = **860 records**
* **Total Entries per Modality:** **1,580 records**

### 4.3 Isolation of Padded Duplicate Samples
Our audit revealed that out of 1,580 records per modality:
* **1,425 records** are genuine unique photographic captures.
* **155 records** are synthetic duplicates inserted by the authors to balance class counts to exactly 20.
  - In English classes: 457 unique captures, 63 padded duplicates (e.g., F, H, S have 6 duplicate copies each; G has 3 duplicates; L, M, W have 4 duplicates each; T has 5 duplicates).
* **Manifest Defense:** In `phase2_alphabet_manifest.csv`, all 155 duplicate rows have `is_padded_duplicate=True` and reference `duplicate_of_index`. They are excluded from validation and test splits to prevent accuracy inflation.

---

## 5. Dataset B (Static ISL 102k) Assessment

* **DOI:** `10.17632/7tsw22y96w.1`
* **Size:** 6.21 GB (6,668,207,865 bytes) — ZIP64 archive.
* **Contents:** 102,470 static images across English (26), Numerals (10), Hindi Vowels (8).
* **Limitations Identified:**
  - J and Z are only final static freeze-frames (no temporal motion).
  - No signer ID annotations.
  - Contains research-only clause alongside CC BY 4.0.
* **Action:** Cataloged as an external reference in `phase2_dataset_summary.json`. Not loaded into active working sets.

---

## 6. MediaPipe Feature Compatibility Verification

Verification test `test_mediapipe_alphabet_compat.py` confirmed:
1. **Model:** `LandmarkExtractor` with `hand_landmarker.task` and `pose_landmarker_full.task`.
2. **Standard Vector Length:** 108 floats:
   - Upper-body Pose: 12 keypoints $\times$ 2 $(x, y)$ = 24 dimensions.
   - Left Hand: 21 keypoints $\times$ 2 $(x, y)$ = 42 dimensions.
   - Right Hand: 21 keypoints $\times$ 2 $(x, y)$ = 42 dimensions.
3. **Single-Handed Behavior:** Missing non-dominant hand cleanly zero-pads 42 dimensions with no NaNs or Infinities.
4. **Double-Handed Behavior:** Both left and right hand keypoints (84 dimensions) are populated.
5. **Phase 1 Model Interoperability:** Exactly matches the feature space of the 25-class lexical BiLSTM model.

---

## 7. Operational Readiness & Downstream Handoff

* **Dataset Preparation Status:** **COMPLETE & VERIFIED**.
* **Zero Model Overwrite:** Checkpoints `checkpoints/best.pt` and `checkpoints/bilstm_best.pt` remain unaltered.
* **Zero UI Disruption:** Streamlit pages and interaction components remain untouched.
* **Next Action:** Ready to proceed immediately to **Phase 2, Step 2: ISL Alphabet & Numeral Feature Extraction Pipeline**.
