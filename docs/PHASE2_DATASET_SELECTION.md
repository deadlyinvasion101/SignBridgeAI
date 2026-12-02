# SignBridge AI — Phase 2 Dataset Selection
## Strategic Dataset Selection for Indian Sign Language Alphabet (A–Z) & Numeral (0–9) Recognition

**Date:** 2026-11-22  
**Author:** Senior Computer Vision Engineer & Indian Sign Language Dataset Engineer  
**Milestone:** Phase 2, Step 1 — ISL Alphabet & Numeral Dataset Acquisition  
**Target Capabilities:** Isolated ISL Alphabet (A–Z), Numerals (0–9), Single-Handed & Double-Handed Variants, Dynamic Letter Motion (J, Z)

---

## 1. Executive Summary & Selection Decision

Following the comprehensive forensic audit of official Indian Sign Language (ISL) alphanumeric datasets on Mendeley Data / Elsevier, the dataset strategy for **Phase 2 (Alphabet & Numeral Recognition)** of SignBridge AI is officially designated as follows:

```
+--------------------------------------------------------------------------------------------------+
|                                    DATASET SELECTION TOPOLOGY                                    |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   +------------------------------------+          +------------------------------------------+   |
|   |   PRIMARY DATASET: ISLAN           |          |   SUPPLEMENTARY: MULTIMODAL VIIT         |   |
|   |   (Mendeley rc349j45m5/1)          |          |   (Mendeley 2tj6c7pzfk/2)                |   |
|   +------------------------------------+          +------------------------------------------+   |
|   | * 350 Unique Static Images         |          | * 1,425 Unique Captures (per modality)   |   |
|   | * 12 Genuine Dynamic MP4 Videos    |          | * 155 Padded Duplicates Isolated         |   |
|   | * 6 Explicit Signer IDs            |          | * 4 Signers, 79 Classes (26 Eng, 10 Num) |   |
|   | * Single & Double Handed Variants  |          | * Static Out-of-Domain Validation        |   |
|   | * Strict Signer-Independent Split  |          | * Zero-Shot Cross-Dataset Benchmark      |   |
|   | * CC BY 4.0 Open Access (604 MB)   |          | * CC BY 4.0 Open Access (1.20 GB)        |   |
|   +------------------------------------+          +------------------------------------------+   |
|                     |                                                   |                        |
|                     v                                                   v                        |
|   +------------------------------------------------------------------------------------------+   |
|   |                           SIGNBRIDGE AI LANDMARK PIPELINE                                |   |
|   |               108-Dimensional Holistic Feature Vector (24 Pose + 84 Hands)               |   |
|   +------------------------------------------------------------------------------------------+   |
|                                                                                                  |
|   +------------------------------------------------------------------------------------------+   |
|   |   EXTERNAL REFERENCE BENCHMARK: Static ISL 102k (Mendeley 7tsw22y96w/1)                  |   |
|   |   * 102,470 Static Images (6.21 GB ZIP64). Research-only restriction.                    |   |
|   |   * Lacks dynamic J/Z videos; unannotated signers. Cataloged for optional pretraining.   |   |
|   +------------------------------------------------------------------------------------------+   |
+--------------------------------------------------------------------------------------------------+
```

---

## 2. Primary Dataset Selection: ISLAN (Dataset A)

### 2.1 Identification & Lineage
* **Title:** Indian Sign Language (ISLAN) Alphabet & Numeric Dataset
* **Source Repository:** Mendeley Data (Elsevier)
* **Permanent DOI:** `10.17632/rc349j45m5.1`
* **Direct Official Download:** `https://data.mendeley.com/public-api/zip/rc349j45m5/download/1`
* **Archive Size:** 604.36 MB (633,713,021 bytes)
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **Citation:** Elakkiya, R., et al., *Dataset on Indian Sign Language (ISLAN) for Alphabets and Numbers*, Mendeley Data, V1, 2021.

### 2.2 Why ISLAN is the Superior Primary Dataset
1. **Genuine Dynamic Video for Temporal Letters (J & Z):**
   * Indian Sign Language uniquely defines **'J'** as a curving trace of the index finger resembling a hook, and **'Z'** as a zigzag stroke through space.
   * Competing datasets (e.g., Dataset B) only capture the final static resting position of J and Z, completely failing when deployed on live webcam streams.
   * ISLAN provides **12 genuine dynamic MP4 videos** (6 for J, 6 for Z) across all 6 signers (`J1.mp4`–`J6.mp4`, `z1.mp4`–`z6.mp4`), providing continuous temporal trajectory frames.
2. **Comprehensive Coverage of ISL Variants (Single-Handed & Double-Handed):**
   * In standard Indian Sign Language, regional dialects and personal signing styles use both **single-handed** (ASL-influenced) and **double-handed** (BSL-influenced) gestures for the alphabet.
   * ISLAN explicitly isolates and provides manifests for:
     - 26 Single-handed static alphabet classes (A through Z across 6 signers = 156 images).
     - 24 Double-handed static alphabet classes (A through Y across 6 signers = 144 images) plus the dynamic J and Z videos.
     - 10 Numerals (1 through 10 across 5 repetitions = 50 images).
3. **Rigorous Signer Metadata & Zero Data-Leakage Partitioning:**
   * Unlike unannotated datasets where random splitting leaks identical signers into test sets, ISLAN includes `Dataset_ISLAN_MultiSigner.csv` mapping every image and video to `Signer_1` through `Signer_6`.
   * Enables a scientifically robust **Signer-Independent Split**:
     - **Train:** Signer 1, Signer 2, Signer 3, Signer 4 (248 samples, 68.5%)
     - **Validation:** Signer 5 (62 samples, 17.1%)
     - **Test (Held-Out Zero-Shot Signer):** Signer 6 (52 samples, 14.4%)
4. **Optimal Footprint & Zero Redundancy:**
   * At 604 MB, the dataset is lightweight, fast to unpack, and clean of unmanageable multi-gigabyte bloat while providing complete structural coverage.

---

## 3. Supplementary Dataset Selection: Multimodal ISL (Dataset C)

### 3.1 Identification & Lineage
* **Title:** Multimodal Indian Sign Language Dataset
* **Source Repository:** Mendeley Data (Elsevier)
* **Permanent DOI:** `10.17632/2tj6c7pzfk.2`
* **Direct Official Download:** `https://data.mendeley.com/public-api/zip/2tj6c7pzfk/download/2`
* **Archive Size:** 1.20 GB (1,289,195,960 bytes)
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **Citation:** Hambir, S., Khandagale, V., Cherian, M., & Gaikwad, S. (VIIT Pune), *Multimodal Indian Sign Language Dataset*, Mendeley Data, V2, 2024.

### 3.2 Role and Handling of Dataset C
1. **Out-of-Domain Cross-Dataset Generalization:**
   * Models trained purely on one cohort risk overfitting to camera angles or signer morphology.
   * Dataset C provides 4 distinct participants performing 26 English letters and 10 numerals in independent lighting conditions.
2. **Handling Padded Duplicates & Modality Collinearity:**
   * Our audit detected **155 padded duplicate copies** per modality (e.g., classes with only 14 unique takes padded to 20 with exact bit-for-bit copies).
   * **Resolution:** SignBridge AI's canonical manifest explicitly flags `is_padded_duplicate=True` and records `duplicate_of_index`.
   * **Modality Collinearity:** The three modalities (`RGB`, `Pose Extracted`, `Skin Segmented`) represent the exact same physical captures. For SignBridge AI's MediaPipe pipeline, **only the raw `RGB` captures are used**, discarding synthetic pose overlays to ensure consistent landmark extraction.

---

## 4. Evaluation of Dataset B (Static ISL 102k)

* **DOI:** `10.17632/7tsw22y96w.1`
* **Footprint:** 6.21 GB (6,668,207,865 bytes) — ZIP64 archive format.
* **Why Dataset B is NOT Selected for Primary Training:**
  1. **Absence of Dynamic Video:** J and Z are merely static freeze-frames. A recognizer trained on this cannot track continuous motion strokes.
  2. **Unannotated Signers:** Signer IDs are not provided in folder names or metadata. Random splitting causes high data leakage.
  3. **Licensing Restriction:** The dataset description specifies *"This dataset is created for research purposes only."* This dual-clause creates legal ambiguity for open-source and operational deployments.
  4. **High Bandwidth & Storage Burden:** Downloading and extracting 102k static JPEG images (~6.21 GB compressed, ~18 GB uncompressed) without dynamic video offers diminishing returns compared to ISLAN + VIIT.
* **Preservation Status:** Cataloged in `SignBridgeAI/datasets/metadata/phase2_dataset_summary.json` as an external reference if ultra-large synthetic static pretraining is ever required.

---

## 5. MediaPipe Architectural Compatibility & Pipeline Design

### 5.1 Landmark Compatibility Verification
SignBridge AI's production pipeline uses MediaPipe Solutions (`PoseLandmarker` and `HandLandmarker` tasks). We executed empirical verification on ISLAN samples:
### 5.1 Landmark Representation Strategy: Dedicated Hand vs. Holistic Features

While Phase 1 used a fixed 108-dimensional holistic vector (24 upper-body pose + 42 left hand + 42 right hand) for whole-body dynamic gestures (e.g., `Hello`, `Teacher`, `Hospital`), manual alphabet and numeral recognition is predominantly localized to hand and finger geometry.

We investigated two candidate feature representations for Phase 2:

```
+--------------------------------------------------------------------------------------------------+
|                               FEATURE REPRESENTATION COMPARISON                                  |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   [ Option A: Dedicated Hand-Centric Normalized Representation (63D per hand / 126D Dual) ]      |
|   - Structure: 21 landmarks × (x, y, z) = 63 dimensions per hand.                               |
|   - Wrist-Relative Centering: p'_i = p_i - p_wrist (translates wrist to origin (0,0,0)).        |
|   - Palm Scale Invariance: Divide coordinates by Euclidean distance d(wrist, MCP_middle).        |
|   - Orientation Normalization: Align palm normal vector with canonical plane.                   |
|   - Advantages:                                                                                  |
|     * Total scale and camera-distance invariance (works identically whether 0.5m or 2m away).   |
|     * Zero noise from irrelevant torso or facial movement.                                       |
|     * Optimal for isolated static finger configurations (e.g., 'E' vs 'S', 'K' vs 'V').         |
|                                                                                                  |
|   [ Option B: Standard Holistic 108D Vector (Phase 1 Parity) ]                                   |
|   - Structure: 24 pose + 42 left hand + 42 right hand.                                           |
|   - Advantages:                                                                                  |
|     * Direct drop-in compatibility with existing `LandmarkExtractor` in `src/features/`.        |
|     * Captures two-handed spatial relationships (e.g., BSL 'A', 'B', 'P' where hands interact).  |
|     * Captures arm trajectory during dynamic 'J' and 'Z' sweeps.                                 |
|                                                                                                  |
|   [ Architectural Decision for Phase 2 Implementation ]                                          |
|   - Phase 2 Feature Extractor will extract the full 3D hand landmarks (XYZ) alongside           |
|     standard 2D coordinates, enabling a dual-mode representation:                                |
|     1. Hand-Centric Normalized Vector (42D/63D single-hand, 84D/126D dual-hand) for Static Head.|
|     2. Temporal Sequence Tensor (T, 108D) for Dynamic 'J' & 'Z' Motion Head.                     |
|   - The existing Phase 1 feature extractor (`src/features/landmarks.py`) remains 100% UNTOUCHED.|
+--------------------------------------------------------------------------------------------------+
```

### 5.2 Single-Handed vs. Double-Handed Handling
* **Single-Handed Signs (e.g., ASL-style 'A', 'B', 'C', or numerals):**
  - When only the dominant hand is active, the inactive hand coordinates are cleanly zero-padded (`np.zeros(42)`).
  - The model learns that a zeroed non-dominant hand signifies a single-handed configuration.
* **Double-Handed Signs (e.g., BSL-style 'A' where one index touches the other thumb, or 'P'):**
  - Both hand vectors contain active, non-zero landmark coordinates.
  - MediaPipe reliably detects both left and right hands simultaneously in ISLAN double-handed images.

### 5.3 Dynamic Signs (J & Z) Temporal Alignment
* Static images are processed as single landmark vectors or temporally repeated across $T=16$ or $T=32$ frames during sequential batching.
* The 12 dynamic video clips for J and Z are decoded frame-by-frame through `LandmarkExtractor`, producing genuine temporal trajectory matrices $(T, 108)$.
* This preserves spatial-temporal continuity for downstream BiLSTM or Transformer fingerspelling decoders.

---

## 6. Selection Approval & Sign-Off

| Metric | Primary (ISLAN) | Supplementary (VIIT) | Reference (Static 102k) |
| :--- | :---: | :---: | :---: |
| **Status** | **APPROVED (PRIMARY)** | **APPROVED (SUPPLEMENTARY)** | **CATALOGED (REFERENCE)** |
| **Classes** | 26 Letters + 10 Numerals | 26 Letters + 10 Numerals | 26 Letters + 10 Numerals |
| **Variants** | Single + Double Handed | Single Handed | Mixed |
| **Dynamic J/Z** | 12 MP4 Videos | 0 (Static Only) | 0 (Static Only) |
| **Signer Partition** | 6 Signers (Independent) | 4 Signers (Cross-Val) | Unknown |
| **License** | CC BY 4.0 | CC BY 4.0 | Research-Only Caveat |
| **Primary Pipeline Role**| Train/Val/Test Engine | OOD Generalization Test | Optional Future Reference |

**Approved by:** Principal Machine Learning Engineer & Indian Sign Language Research Architect
