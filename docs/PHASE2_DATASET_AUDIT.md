# SignBridge AI — Phase 2 Dataset Audit
## Forensic Investigation of Indian Sign Language Alphabet (A–Z) & Numeral (0–9) Datasets

**Date:** 2026-11-22  
**Auditor:** Senior Computer Vision Engineer & ISL Dataset Engineer  
**Milestone:** Phase 2, Step 1 — ISL Alphabet & Numeral Dataset Acquisition  
**Scope:** Forensic evaluation of Dataset A (ISLAN), Dataset B (Static ISL 102k), and Dataset C (Multimodal VIIT)  

---

## 1. Executive Summary

To expand SignBridge AI beyond its verified 25 isolated lexical signs into a complete fingerspelling, name decoding, and alphanumeric system, a forensic audit was conducted on three candidate Indian Sign Language (ISL) alphanumeric datasets hosted on official repositories (Mendeley Data / Elsevier).

The audit established that:
1. **ISLAN (Dataset A)** is the **optimal primary dataset** for Phase 2: it provides clean single-handed and double-handed static signs across 6 discrete signers, and crucially provides **12 genuine dynamic MP4 video recordings for dynamic letters J and Z**.
2. **Dataset B (Static ISL 102k)** is a massive 6.21 GB static image benchmark with 102,470 samples, but **lacks temporal dynamic video recordings** (J and Z are static final freeze-frames) and carries a research-only clause.
3. **Dataset C (Multimodal VIIT)** is a valuable supplementary benchmark (79 classes, 4 participants), but contains **155 padded duplicate entries** across modalities and contains static-only captures.

---

## 2. In-Depth Audit of Candidate Datasets

### 2.1 Dataset A — ISLAN (Indian Sign Language Alphanumeric Dataset)

* **Official Source URL:** [https://data.mendeley.com/datasets/rc349j45m5/1](https://data.mendeley.com/datasets/rc349j45m5/1)
* **Direct Official Zip API:** `https://data.mendeley.com/public-api/zip/rc349j45m5/download/1`
* **DOI:** `10.17632/rc349j45m5.1`
* **Published Date:** 2021
* **Author / Institution:** R, Elakkiya et al.
* **Archive Size:** 633,713,021 bytes (604.36 MB)
* **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**
* **Redistribution & Commercial Terms:** Permissible with proper academic attribution.

#### Forensic Structural Analysis:
Inspection of the archive's central directory revealed that the archive bundles four official CSV manifest files:
1. `Dataset_ISLAN_Alphabet_Single_Handed.csv` (156 entries)
2. `Dataset_ISLAN_Alphabet_Double_Handed.csv` (156 entries)
3. `Dataset_ISLAN_Numeric.csv` (50 entries)
4. `Dataset_ISLAN_MultiSigner.csv` (362 entries)

#### The "700 Images / 24 Videos vs. 350 Images / 12 Videos" Discrepancy Resolved:
The landing page states: *"700 sign images and 24 sign videos, but identifies 350 unique images and 12 unique videos."* Forensic audit confirms the exact cause:
* The archive contains two internal sub-archives: `Alphabets.zip` + `Numbers.zip` (categorized by class) AND `Multi-Signers.zip` (categorized by signer folder).
* **Every single sample is duplicated across both folder hierarchies.**
* **Actual Unique Sample Inventory:**
  - **350 Unique Static Images:**
    - 156 Single-handed A–Z (`a1.jpg` to `z6.jpg`, 26 classes $\times$ 6 signers).
    - 144 Double-handed static A–Z (`A1.jpg` to `Y6.jpg`, 24 classes $\times$ 6 signers).
    - 50 Numerals 1–10 (`11.jpg` to `105.jpg`, 10 classes $\times$ 5 repetitions).
  - **12 Unique Dynamic MP4 Videos:**
    - 6 dynamic videos for **'J'**: `J1.mp4`, `J2.mp4`, `J3.mp4`, `J4.mp4`, `J5.mp4`, `J6.mp4` across Signers 1 to 6.
    - 6 dynamic videos for **'Z'**: `z1.mp4`, `z2.mp4`, `z3.mp4`, `z4.mp4`, `z5.mp4`, `z6.mp4` across Signers 1 to 6.
  - $350 \times 2 = 700$ images; $12 \times 2 = 24$ videos.

#### Signer Metadata & Splitting Feasibility:
* Signer IDs (`Signer_1` through `Signer_6`) are explicitly tagged for all 362 entries in `Dataset_ISLAN_MultiSigner.csv`.
* **True Signer-Independent Splitting is 100% FEASIBLE:**
  - **Train:** Signer 1, Signer 2, Signer 3, Signer 4 (248 samples, 68.5%)
  - **Validation:** Signer 5 (62 samples, 17.1%)
  - **Test (Held-Out Zero-Shot Signer):** Signer 6 (52 samples, 14.4%)

---

### 2.2 Dataset B — Static ISL English Alphabet and Numerals

* **Official Source URL:** [https://data.mendeley.com/datasets/7tsw22y96w/1](https://data.mendeley.com/datasets/7tsw22y96w/1)
* **Direct Official Zip API:** `https://data.mendeley.com/public-api/zip/7tsw22y96w/download/1`
* **DOI:** `10.17632/7tsw22y96w.1`
* **Published Date:** 2021
* **Authors:** R, Elakkiya; S, Selva Nidhyananthan; R, Anand
* **Archive Size:** 6,668,207,865 bytes (6.21 GB)
* **Archive Format:** **ZIP64 Format** (required due to size exceeding 4.0 GB).
* **License & Restrictions:**
  - Metadata specifies CC BY 4.0.
  - **Critical Legal Caveat:** The published description explicitly specifies: *"This dataset is created for research purposes only."* This dual-statement restricts commercial or unconstrained redistribution.

#### Contents & Limitations:
* **Scale:** 102,470 static images across:
  - 26 English letters (A–Z)
  - 10 Numerals (0–9)
  - 8 Hindi Vowels
* **Participant Diversity:** High demographic variance (children, teenagers, adults, varied skin tones and indoor backgrounds).
* **Dynamic Signs Limitation:** Dynamic letters (J and Z) are captured **only as static final freeze-frames**. A model trained solely on Dataset B will fail to recognize dynamic J/Z gestures in streaming webcam video.
* **Signer Metadata:** Lacks per-image signer ID manifests; samples are grouped by class folder. Signer-independent splitting is not mathematically verifiable without manual facial clustering.

---

### 2.3 Dataset C — Multimodal ISL Dataset (Supplementary Candidate)

* **Official Source URL:** [https://data.mendeley.com/datasets/2tj6c7pzfk/2](https://data.mendeley.com/datasets/2tj6c7pzfk/2)
* **Direct Official Zip API:** `https://data.mendeley.com/public-api/zip/2tj6c7pzfk/download/2`
* **DOI:** `10.17632/2tj6c7pzfk.2`
* **Published Date:** 2024
* **Authors:** Hambir, Khandagale, Cherian, Gaikwad (VIIT Pune)
* **Archive Size:** 1,289,195,960 bytes (1.20 GB)
* **License:** **CC BY 4.0** (Open Access)

#### Forensic Structural Analysis:
* Bundles `class_summary.csv`, `manifest.csv`, `build_progress.log`, and `Dataset.zip`.
* Captures 79 classes across 3 index-aligned modalities:
  1. `RGB/` (Raw color photos)
  2. `Pose Extracted/` (OpenCV landmark overlays)
  3. `Skin Segmented/` (Binary skin masks)
* **Total Entries per Modality:** 1,580 entries ($79 \text{ classes} \times 20 \text{ slots}$). Total images: 4,740.

#### Critical Duplicate & Padding Audit:
Audit of `manifest.csv` and `class_summary.csv` reveals deliberate padding:
* In English (26 classes $\times$ 20 slots = 520 entries):
  - **457 Unique Photographic Captures**
  - **63 Padded Duplicate Entries** (e.g., F, H, S have only 14 unique captures and 6 duplicates; G has 3 duplicates; L, M, W have 4 duplicates each; T has 5 duplicates).
* Across all 79 classes:
  - **1,425 Unique Captures**
  - **155 Padded Duplicate Copies** per modality.
* **Modality Collinearity:** All 3 modalities represent identical moments in time. They cannot be split across train and test.

---

## 3. Comparative Dataset Assessment Matrix

| Dimension | Dataset A (ISLAN) | Dataset B (Static ISL 102k) | Dataset C (Multimodal VIIT) |
| :--- | :---: | :---: | :---: |
| **Primary Task** | ISL Alphabet (A–Z) & Numerals | Large-Scale Static ISL | Multimodal Static ISL |
| **Archive Footprint** | **604.36 MB** | 6.21 GB | 1.20 GB |
| **Unique Static Images** | 350 | 102,470 | 1,425 unique (per modality) |
| **Dynamic Videos** | **12 MP4 videos (J & Z)** | **0 (Only static frames)** | **0 (Only static photos)** |
| **Signer Count** | **6 explicit signers** | Multiple (unannotated) | 4 participants |
| **Signer-Independent Split** | **VERIFIED FEASIBLE** | NOT FEASIBLE (Unannotated) | Partially Feasible (Index-based) |
| **Dynamic J / Z Coverage** | **Genuine temporal motion** | Static final frame | Static final frame |
| **Single & Double Handed** | **Both variants documented** | Mixed | Single variant per class |
| **Attribution & License** | CC BY 4.0 (Commercial OK) | CC BY 4.0 + Research Only | CC BY 4.0 (Commercial OK) |
| **Duplicate Pollution** | None in unique set | Unknown | 155 padded duplicates |

---

## 4. Conclusion & Audit Recommendation

1. **Dataset A (ISLAN)** is **APPROVED as the PRIMARY DATASET** for Phase 2. Its explicit signer IDs, clean single/double-handed separation, and genuine 12 dynamic video clips for J and Z make it scientifically sound for model training and zero-shot signer testing.
2. **Dataset C (Multimodal)** is **APPROVED as a SUPPLEMENTARY STATIC BENCHMARK**. It provides out-of-domain cross-dataset testing on 26 English letters and 10 numerals, provided padded duplicate entries are isolated.
3. **Dataset B (Static ISL 102k)** is cataloged as a massive background reference, but is not selected for primary training due to its 6.21 GB footprint, lack of dynamic video, research-only restriction, and unannotated signer IDs.
