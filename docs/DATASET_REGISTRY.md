# SignBridge AI — Indian Sign Language Dataset Registry

**Date:** 2026-11-22  
**Purpose:** Comprehensive architectural inventory and licensing audit of official Indian Sign Language datasets to guide future training for isolated recognition, manual alphabet, continuous fingerspelling, and sentence translation.

---

## 1. Primary Dataset Comparison Matrix

| # | Dataset Name | Focus Domain | Samples / Videos | Vocabulary / Classes | Signers | License | Direct Public Access? |
| :-: | :--- | :--- | :-: | :-: | :-: | :---: | :-: |
| **1** | **INCLUDE** | Isolated Signs | 4,287 videos | 263 word signs | ~7 deaf students | Academic / Non-Commercial | Yes (Zenodo / HuggingFace) |
| **2** | **ISLAN** | Manual Alphabet (A–Z) & Digits (0–9) | 700 images, 24 videos | 36 classes (26 letters, 10 digits) | 6 signers | CC BY 4.0 | Yes (Mendeley Data) |
| **3** | **ISL-FS / Dense** | Continuous Fingerspelling | 1,308 manual segments + 11.7k mined | Words & Character frame bounds | Multiple (ISH News) | Open Research / Manifests | Partial (CSV public; videos via YouTube/iSign) |
| **4** | **FDMSE-ISL** | Large-scale Isolated Signs | 40,033 videos (multi-angle) | 2,002 daily words | 20 deaf adults (10M / 10F) | CC BY 4.0 (Preprint) / Data on Request | Institutional Request (RKMVERI) |
| **5** | **ISL-CSLTR** | Continuous Sentence Recognition | 700 videos, 18.8k frames | 100 sentences | 7 signers (2 native, 5 volunteers) | CC BY 4.0 | Yes (Mendeley Data) |
| **6** | **ISLVT** | Dual-Angle Sentence Translation | 152 videos (front + side) | 76 sentence pairs | 1 professional signer | CC BY 4.0 | Yes (Mendeley Data) |
| **7** | **ISLTranslate** | Large-scale Continuous Translation | 31,222 sentence pairs | Continuous domain | Multiple (ISLRTC & DEF) | CC BY-NC 4.0 | Yes (ACL / GitHub / Google Drive) |
| **8** | **Amrita SLR** | Isolated Gesture Recognition | ~800 videos (16/class) | 50 signs | 7 signers | CC BY 4.0 | Yes (Mendeley Data) |

---

## 2. In-Depth Dataset Profiles

### 1. INCLUDE (Indian Lexicon Sign Language Dataset)
* **Official URLs:** 
  * HuggingFace: https://huggingface.co/datasets/ai4bharat/INCLUDE
  * Zenodo: https://zenodo.org/records/4010759
  * Reference Paper: Sridhar et al., ACM Multimedia 2020.
* **Intended Task:** Isolated word-level ISL sign recognition.
* **Modalities:** High-resolution RGB video recordings (`.MOV` / `.MP4`).
* **Scale:** 4,287 videos across 263 classes (grouped into 15 semantic categories).
* **Signers:** Deaf students from St. Louis School for the Deaf, Chennai (~7 signers).
* **Annotations:** Word gloss labels, video metadata, official train/test split files.
* **License:** MIT License for repository tools; Academic / Non-commercial for dataset videos.
* **Hardware Suitability (RTX 4050 6GB):** Excellent. Pre-extracting 108-D MediaPipe features reduces the entire 40+ GB video corpus to ~2.5 GB of NumPy arrays, training in under 15 minutes.
* **Limitations & Overlaps:** Splits do NOT partition signers; significant recording session and signer visual overlap between train and test splits.

---

### 2. ISLAN (Indian Sign Language Alphanumeric Dataset)
* **Official URL:** https://data.mendeley.com/datasets/rc349j45m5/1
* **DOI:** `10.17632/rc349j45m5.1`
* **Intended Task:** Isolated Indian Sign Language alphabet (A–Z) and number (0–9) recognition.
* **Modalities:** 700 JPEG images (static handshapes) and 24 MP4 videos (dynamic motion letters).
* **Scale:** 36 classes (English letters A–Z and digits 0–9).
* **Signers:** 6 volunteer signers.
* **Key Feature:** Captures both **single-handed and double-handed** variations. Static letters are provided as images; motion letters (**'J'** and **'Z'**) are provided as videos.
* **License:** Creative Commons Attribution 4.0 International (CC BY 4.0).
* **Hardware Suitability:** Highly lightweight (<500 MB). Ideal for training a dedicated character classification head.
* **Limitations:** Limited signer diversity (6 individuals); indoor laboratory conditions.

---

### 3. ISL-FS & ISL-FS-Dense (Continuous Fingerspelling Dataset)
* **Official URLs:**
  * HuggingFace: https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling
  * Project Page: https://kirandevraj.github.io/ISL-Fingerspelling/
  * Research Paper: Devraj et al., ACL 2025 Workshop / ICPR.
* **Intended Task:** Continuous fingerspelling recognition and out-of-vocabulary proper noun / name decoding.
* **Modalities:** MP4 video segments with synchronized text annotations.
* **Scale:** 1,308 manually curated segments (14,682 characters across 125k frames) + 11,700 automatically mined segments.
* **Signers:** Broadcast signers from the *ISH News* YouTube channel.
* **License:** Academic research open access.
* **Hardware Suitability:** Moderate. Sequence lengths are variable; requires CTC (Connectionist Temporal Classification) decoder.
* **CRITICAL AUDIT FINDINGS:**
  1. **ISL-FS-Dense Download Availability:** While the research paper describes dense frame-level character boundaries, the primary public Hugging Face repository only bundles `fingerspelling_annotations.csv` and `localization_timestamps.csv`. The raw source videos must be cropped using the provided timestamps or downloaded from external source URLs.
  2. **Catastrophic Text-Leakage Risk in Raw Videos:** ISH News source videos contain **prominent on-screen open captions / subtitles** displaying the exact target words. An end-to-end vision model (3D CNN or Vision Transformer) trained on raw pixel frames will trivially learn to OCR the subtitles rather than recognizing hand movements. **Mitigation:** MediaPipe landmark coordinate extraction naturally prevents this leakage by extracting only body skeleton coordinates, ignoring screen text entirely.

---

### 4. FDMSE-ISL (Ramakrishna Mission Vivekananda University)
* **Official URL:** https://cs.rkmvu.ac.in/~isl/dataset.html
* **Reference Paper:** Patra et al., arXiv:2407.14224 (2024).
* **Intended Task:** Large-scale isolated ISL recognition.
* **Scale:** **40,033 videos** across **2,002 vocabulary classes**.
* **Signers:** 20 native deaf adult signers (10 male, 10 female).
* **Modalities:** 3 synchronized camera angles (left, front, right at 60 fps).
* **License:** CC BY 4.0 for research preprints; dataset provided under institutional agreement.
* **Access Procedure:** Must be formally requested via institutional email (`soumitra.samanta@gm.rkmvu.ac.in`). Not a direct one-click public download.
* **Hardware Suitability:** Raw video corpus exceeds 200 GB. Cannot be stored or trained raw on a 512 GB SSD. Must be processed remotely or ingested in selective vocabulary batches.

---

### 5. ISL-CSLTR (Continuous Sign Language Translation and Recognition)
* **Official URL:** https://data.mendeley.com/datasets/kcmpdxky7p/1
* **DOI:** `10.17632/kcmpdxky7p.1`
* **Intended Task:** Continuous ISL sentence translation and sign language recognition.
* **Scale:** 100 sentences, 700 fully annotated continuous videos, 18,863 sentence-level frames, 1,036 word images.
* **Signers:** 7 signers (2 native deaf signers from Navajeevan Residential School for the Deaf + 5 student volunteers).
* **License:** CC BY 4.0 (Commercial and Non-Commercial permissible with attribution).
* **Hardware Suitability:** Small-to-medium (~2 GB). Ideal for testing continuous sentence segmentation and sequence-to-sequence translation models on local GPU.

---

### 6. ISLVT (Indian Sign Language Video and Text Dataset for Sentences)
* **Official URL:** https://data.mendeley.com/datasets/98mzk82wbb/1
* **DOI:** `10.17632/98mzk82wbb.1`
* **Intended Task:** Dual-angle continuous sentence translation (English - Marathi - ISL).
* **Scale:** 76 sentence pairs, 152 videos (front and side angles).
* **Signers:** 1 professional signer.
* **License:** CC BY 4.0.
* **Hardware Suitability:** Very small (<500 MB).
* **Limitations:** Single signer; small sentence count. Useful primarily for multi-view validation.

---

### 7. ISLTranslate (Continuous Educational Sentence Translation)
* **Official URL:** https://aclanthology.org/2023.findings-acl.665/
* **GitHub:** https://github.com/Exploration-Lab/ISLTranslate
* **Intended Task:** Large-scale continuous ISL-to-English translation.
* **Scale:** **31,222 sentence and phrase pairs**.
* **Signers:** Certified instructors from ISLRTC and Deaf Enabled Foundation (DEF).
* **Key Advantage:** The repository provides **pre-extracted MediaPipe Holistic pose features**, drastically reducing raw video storage requirements.
* **License:** CC BY-NC 4.0 (Non-Commercial).
* **Hardware Suitability:** High if using the pre-extracted features; trains well on RTX 4050 GPU using Transformer / GRU sequence-to-sequence networks.

---

### 8. Amrita SLR
* **Official URL:** https://data.mendeley.com/datasets/dtg9s785v8/1
* **DOI:** `10.17632/dtg9s785v8.1`
* **Intended Task:** Isolated sign gesture recognition.
* **Scale:** 50 sign classes, ~800 videos (~16 samples per class).
* **Signers:** 7 signers across multiple age groups and postures (sitting and standing).
* **License:** CC BY 4.0.
* **Hardware Suitability:** Lightweight (<1 GB). Excellent secondary evaluation benchmark to test cross-dataset domain adaptation.
