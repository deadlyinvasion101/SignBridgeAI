# SignBridge AI — Master Dataset Status & Asset Registry

**Audit Date:** 2026-11-23  
**Auditor:** Principal AI/ML Engineer & ISL Research Specialist  
**Project:** SignBridge AI (Final-Year B.Tech CSE Project)  
**Strict Mode:** Forensic File Verification (Zero Dataset Alterations)  

---

## 1. Dataset Classification Overview

| Category | Datasets Included | Status in Repository |
| :--- | :--- | :--- |
| **Group A: Currently Used Datasets** | AI4Bharat INCLUDE (Pilot 25 Subset), ISLAN (Alphanumeric Mendeley) | Raw media, extracted features, and trained checkpoints actively in production. |
| **Group B: Downloaded / Prepared but Unused** | Multimodal_ISL_VIIT, Static_ISL_102k (Index only) | Manifests, class tables, and indexes present; not fed into current model training. |
| **Group C: Research Candidates for Continuous ISL** | ISL-FS (Fingerspelling), ISL-CSLTR (Continuous Signs), ISLTranslate, iSign | Evaluated in roadmap literature; required for Milestones 3, 4, 5, and 6. |
| **Group D: Not Yet Acquired** | Broad broadcast news corpora with subtitles (requires open-caption scrubbing) | Excluded due to subtitle visual text leakage risks. |

---

## 2. Group A: Currently Used Datasets

### 1. AI4Bharat INCLUDE (Pilot 25 Subset)
* **Source & Origin:** AI4Bharat Consortium, IIT Madras (ACM Multimedia 2020).
* **License:** **CC BY 4.0 (Verified)**.
* **Modality:** Full HD Video (`.MOV` / `.MP4`, 1920×1080 @ 25 FPS, average duration 2.45 sec).
* **Total Physical Samples on Disk:** **498 video clips** (6.22 GB total footprint).
* **Semantic Classes (25 Signs):**
  - *Greetings (3):* `Hello`, `Thank You`, `Namaste`
  - *Pronouns (5):* `I`, `You`, `He`, `She`, `We`
  - *Adjectives (5):* `Happy`, `Sad`, `Good`, `Bad`, `Cold`
  - *Jobs (4):* `Doctor`, `Teacher`, `Police`, `Engineer`
  - *Places (4):* `Hospital`, `School`, `House`, `Home`
  - *People / Family (4):* `Father`, `Mother`, `Brother`, `Sister`
* **Signers:** Multiple diverse Indian deaf and native signing contributors.
* **Splits & Methodology:**
  - `train`: 358 videos (71.9%)
  - `val`: 45 videos (9.0%)
  - `test`: 95 videos (19.1%)
* **Signer Independence:** Cleanly segregated held-out video instances; zero frame leakage across splits.
* **Extracted Feature Format:** 498 `.npy` files at `datasets/processed/pilot25/` (64 frames $\times$ 108 coordinate features: 12 pose + 42 left hand + 42 right hand).
* **Current Model Usage:** Primary training, validation, and testing corpus for Phase 1 BiLSTM + Attention (`checkpoints/best.pt`).
* **Known Limitations:** Scope strictly limited to 25 isolated signs. Videos are pre-trimmed to start/stop boundaries.

---

### 2. ISLAN (Indian Sign Language Alphanumeric)
* **Source & Origin:** Mendeley Data (DOI: `10.17632/rc349j45m5.1`), Acharya Institute / Dr. M. C. Padma.
* **License:** **CC BY 4.0 (Verified)**.
* **Modality:** Static Color Images (`.jpg`) + Short Trajectory Video Clips (`.mp4`).
* **Total Physical Samples on Disk:** **362 items** (350 static images + 12 dynamic mp4 videos).
* **Classes Covered:**
  - *Static Letters (24):* `A`, `B`, `C`, `D`, `E`, `F`, `G`, `H`, `I`, `K`, `L`, `M`, `N`, `O`, `P`, `Q`, `R`, `S`, `T`, `U`, `V`, `W`, `X`, `Y`
  - *Dynamic Letters (2):* `J`, `Z` (12 total trajectory videos)
  - *Numerals (10):* `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`, `10`
  - *Unsupported:* Digit `0` (Zero sign was never recorded in this corpus).
* **Signers (6 Total):**
  - `Signer_1`, `Signer_2`, `Signer_3`, `Signer_4` (Used for Training)
  - `Signer_5` (Used for Validation)
  - `Signer_6` (Strictly Held-Out Test Signer)
* **Splits & Methodology:**
  - Static Split: 248 train, 62 validation, 52 test (48 successfully extracted).
  - Dynamic Split: 8 train (templates), 2 validation, 2 test.
* **Signer Independence:** **100% Signer-Independent Split**. Signer 6 appears ONLY in the test split.
* **Extracted Feature Format:** 700 static `.npy` (feature + presence mask) and 24 dynamic `.npy` at `datasets/processed/phase2_alphabet/` (128-D feature vector).
* **Current Model Usage:** Powers `AlphabetMLP` (`best_alphabet_mlp.pt`) and prototype DTW trajectory matcher.
* **Known Limitations & Mapping Defects:**
  1. *Held-Out Test Has Zero Numerals:* Signer 6 only performed alphabets A–Z. Numeral test evaluation on an unseen signer is 0 samples.
  2. *Label 10 vs Digit 0:* Source folder `Numbers/10` contains a two-handed 10-finger sign. Previous code erroneously aliased this to digit `0`. This is corrected in `labels.py` by mapping index 0 to `'10'` and flagging `'0'` as unsupported.
  3. *Small Dynamic Set:* Only 1 video per class for validation and test.

---

## 3. Group B: Downloaded / Prepared but Unused Datasets

### 1. Multimodal_ISL_VIIT
* **Source:** Vishwakarma Institute of Information Technology (VIIT) Pune (Mendeley Data).
* **License:** **CC BY 4.0 (Verified)**.
* **Status in Repo:** `datasets/raw/phase2_alphabet/supplementary/multimodal_viit/`. Contains `manifest.csv`, `class_summary.csv`, and `build_progress.log`.
* **Sample Count:** 1,580 annotated metadata entries across 35 ISL alphanumeric classes.
* **Usage Status:** Prepared as a supplementary cross-dataset validation benchmark; **currently unused during model training** to preserve training purity.

### 2. Static_ISL_102k
* **Source:** Kaggle / Mendeley Large-Scale Static ISL Handshape Archive.
* **License:** CC BY 4.0 (with explicit research-only restriction).
* **Status in Repo:** `datasets/raw/phase2_alphabet/restricted/static_isl_102k/`. Contains `README.md` and remote ZIP64 index exploration script.
* **Usage Status:** Remote catalog only; raw images are **not downloaded locally** to avoid bloating disk space.

---

## 4. Group C: Research Candidates for Continuous ISL Translation

| Dataset Name | Primary Modality | Target Milestone | Role in Capstone Objective | License / Availability |
| :--- | :--- | :--- | :--- | :--- |
| **ISL-FS (Fingerspelling)** | Continuous Video Streams | Milestone 3 (Fingerspelling CTC) | Vital for transcribing continuous fingerspelled names and Out-Of-Vocabulary words. | HuggingFace (Devraj et al.) / Academic Research |
| **ISL-CSLTR (Continuous Sign Language)** | Continuous Sentence Video | Milestone 4 & 5 (Segmentation & Continuous Glosses) | Contains uninterrupted continuous signing for coarticulation and rest-state modeling. | Academic Release / CC BY 4.0 |
| **ISLTranslate** | Parallel Video-Gloss-English Text | Milestone 6 (Neural English Translation) | Provides paired ISL gloss sequence to natural English sentence ground truths. | Academic Benchmark |
| **iSign** | Large-scale Sentence Pairs | Milestone 6 (Neural English Translation) | Grammar mapping from ISL SOV to English SVO. | Academic Research |
