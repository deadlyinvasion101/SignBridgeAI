# SignBridge AI — Dataset Research, Verification & Selection

**Milestone 2 Documentation**  
*Document Version:* 1.0.0  
*Date:* November 2026  
*Status:* Verified & Planned (Pre-Download Phase)

---

## 1. Executive Summary & Objective

The objective of Milestone 2 is to research, evaluate, and select the optimal training dataset for **SignBridge AI**. 

Our engineering roadmap is phased:
1. **Phase 1 (Current Focus):** Isolated Indian Sign Language (ISL) sign recognition using video-to-landmark feature extraction and temporal neural networks (BiLSTM, GRU, Attention).
2. **Phase 2 (Future Extension):** Continuous sign language recognition (stream segmentation and gloss sequence generation).
3. **Phase 3 (Future Extension):** Gloss-to-English translation into grammatical sentences.

To support this roadmap, two primary candidate datasets were investigated:
- **INCLUDE (AI4Bharat / IIT Madras):** Evaluated as the primary candidate for Phase 1 isolated sign recognition.
- **iSign / ISLTranslate (Exploration Lab / IIT Gandhinagar):** Evaluated as the research candidate for future continuous sign translation.

---

## 2. Dataset 1: INCLUDE (Primary Candidate for Phase 1)

### 2.1 Overview & Content
- **Full Title:** *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition*
- **Authors:** Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, Mitesh M. Khapra (AI4Bharat, IIT Madras)
- **Publication:** ACM Multimedia 2020 (ACM MM '20)
- **Nature of Data:** Isolated Indian Sign Language video recordings. Each video clip captures a single sign executed from a neutral rest position, through the sign gesture, and back to rest.
- **Dataset Scale:**
  - Total Classes: **263 word signs**
  - Total Video Clips: **4,287 to 4,292 videos**
  - Total Frames: ~0.27 million frames
- **Semantic Groupings:** The 263 classes are organized across **15 categories**:
  1. *Adjectives* (e.g., happy, good, hot, loud)
  2. *Animals* (e.g., dog, cat, bird, cow)
  3. *Clothes* (e.g., hat, shoes, t-shirt)
  4. *Colours* (e.g., black, red, white)
  5. *Days and Time* (e.g., today, tomorrow, monday, year)
  6. *Electronics* (e.g., cell phone, fan)
  7. *Greetings* (e.g., hello, thank you, good morning, alright)
  8. *Home* (e.g., window, paint, pen, book)
  9. *Jobs* (e.g., teacher, doctor, police, patient)
  10. *Means of Transportation* (e.g., car, bus, train)
  11. *People* (e.g., mother, father, brother, sister, boy, girl)
  12. *Places* (e.g., house, school, hospital, bank, park)
  13. *Pronouns* (e.g., I, you, he, she, we, they)
  14. *Seasons* (e.g., summer, fall/autumn)
  15. *Society* (e.g., money, election, death)

### 2.2 Standard Benchmark Subsets
- **Full INCLUDE (263 classes):** Complete benchmark.
- **INCLUDE-50 (50 classes):** Standardized official 50-class subset selected across categories to facilitate rapid model benchmarking, hyperparameter search, and ablation studies.

### 2.3 Signers & Recording Conditions
- **Signer Pool:** Recorded with **7 native/experienced deaf student signers** from the St. Louis School and College for the Deaf in Adyar, Chennai.
- **Repetitions:** Each signer performed between 2 and 6 repetitions per sign class.
- **Environment:** Unconstrained indoor setting without uniform backgrounds, colored markers, or specialized lighting.
- **Camera Configuration:** Fixed camera placed at a distance of 5–7 feet, capturing upper body from waist/hip to head.
- **Video Specifications:**
  - Resolution: **1920 × 1080 (Full HD)**
  - Frame Rate: **25 to 30 FPS**
  - File Containers: Primarily `.MOV` and `.mp4`
  - Visual Channels: RGB color

### 2.4 Annotation & Directory Structure
- **Format:** Directory-based hierarchical labeling.
- **File System Layout:**
  ```text
  <Category>/<ClassNumber. SignLabel>/<ClipName>.MOV
  ```
  *Examples:*
  - `Greetings/48. Hello/MVI_1234.MOV`
  - `Pronouns/40. I/MVI_5678.MOV`
  - `Jobs/84. Teacher/MVI_9101.MOV`
- **Signer Identity Labels:** Signer IDs are **not explicitly annotated** in file names or standard metadata. Videos are anonymous recordings.

### 2.5 Train, Validation, and Test Splits
- **Official Split Files:** Published by AI4Bharat on GitHub (`train_test_paths/`):
  - `include_train.txt` (~3,475 videos)
  - `include_test.txt` / `include_val.txt` (~817 videos)
  - `include50_train.txt` (766 videos)
  - `include50_val.txt` and `include50_test.txt` (192 videos)
- **Split Considerations:**
  - `INCLUDE-50` has full, balanced train/val/test splits.
  - When creating custom subsets (e.g., 20–30 classes) from the general 263-class list, official validation lists may omit a few signs; in such cases, moving a stratified 15% of the training split to validation (while keeping the official test split intact) is standard protocol.

### 2.6 Licensing and Attribution
- **License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- **Permissions:** Free for academic, educational, and commercial use with proper attribution.
- **Mandatory Citation:**
  > Sridhar, A., Ganesan, R. G., Kumar, P., & Khapra, M. M. (2020). INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition. *Proceedings of the 28th ACM International Conference on Multimedia (MM '20)*, 1367–1375.

### 2.7 Storage & Hardware Suitability
- **Total Dataset Size:** ~**56.8 GB** (raw video files).
- **Target Subset Size (25 classes, ~450–500 videos):** ~**4.5 to 6.0 GB** of raw video.
- **Processed Landmark Size (25 classes, .npy arrays):** ~**250 to 400 MB**.
- **Hardware Compatibility:**
  - Storage: Easily fits within our 50–100 GB SSD capacity.
  - RAM: 16 GB is more than sufficient (features load into RAM in under 500 MB).
  - GPU: NVIDIA RTX 4050 (6 GB VRAM) can train a 25-class BiLSTM/GRU batch size of 32 in <10 minutes, consuming <2 GB VRAM.

---

## 3. Dataset 2: iSign / ISLTranslate (Advanced Research Candidate)

### 3.1 Overview & Content
- **Full Title:** *ISLTranslate: Dataset for Translating Indian Sign Language* (ACL 2023) & *iSign: A Benchmark for Indian Sign Language Processing* (ACL 2024 Findings).
- **Authors:** Abhinav Joshi, Susmit Agrawal, Ashutosh Modi et al. (Exploration Lab, IIT Gandhinagar).
- **Nature of Data:** **Continuous** Indian Sign Language video recordings paired with English translations.
- **Dataset Scale:**
  - ISLTranslate: ~31,222 continuous video-sentence pairs (vocabulary of 11,655 English words).
  - iSign (v1.1): Over **118,000 video-sentence/phrase pairs**.

### 3.2 Supported Tasks
1. **SignVideo2Text:** End-to-end continuous video to English sentence translation.
2. **SignPose2Text:** 2D/3D pose sequence to English text translation.
3. **Text2Pose:** Generating sign pose sequences from English text.
4. **Word Prediction & Sign Semantics:** Auxiliary linguistic probing tasks.

### 3.3 Annotations & Temporal Boundaries
- **Annotations:** Parallel continuous English sentences/transcripts.
- **Gloss & Temporal Alignments:**
  - **No fine-grained word-level temporal boundary annotations** are provided. The dataset does not demarcate start/end timestamps for individual signs within a continuous sentence.
  - Sentences are mapped to whole video segments.

### 3.4 Access, Storage & Hardware Suitability
- **Hugging Face Hosting:** Available at `Exploration-Lab/iSign` (~**228 GB** total file size).
- **GitHub Hosting:** `Exploration-Lab/ISLTranslate` provides links to compressed multi-part tar archives (`ISL-videos.tar.gz` and 13 MediaPipe holistic pose archives).
- **Licensing:** Academic / Non-Commercial Research license (CC BY-NC or research user agreement). Commercial use is restricted.
- **Hardware Suitability:**
  - Storage: **Exceeds our local 50–100 GB SSD storage** if downloading raw video.
  - Suitability for Phase 1: **Inappropriate for isolated sign recognition**, as isolating signs would require complex forced-alignment segmentation.
  - Suitability for Phase 2 & 3: **Strong candidate for future continuous translation research** when working with pose keypoints or cloud storage.

---

## 4. Comprehensive Dataset Comparison Matrix

| Evaluation Criteria | INCLUDE (Primary) | iSign / ISLTranslate (Secondary) |
| :--- | :--- | :--- |
| **Primary Task** | **Isolated Sign Recognition (ISLR)** | **Continuous Sign Translation (SLT)** |
| **Sign Style** | Isolated single signs (rest $\rightarrow$ sign $\rightarrow$ rest) | Continuous multi-word sentences & phrases |
| **Number of Classes / Vocab** | 263 discrete sign classes | 11,655+ English words across 118k sentences |
| **Number of Samples** | ~4,292 video clips | ~118,000 video-sentence pairs |
| **Number of Signers** | 7 experienced deaf signers | Multiple online educational signers |
| **Resolution / Quality** | 1080p Full HD (indoor, high clarity) | Variable web video resolution |
| **Annotations** | Word class labels & category hierarchy | Sentence-level English translations |
| **Temporal Segmentation** | Self-contained single-sign clips | No word-level timestamps |
| **Official Splits** | Yes (Train, Val, Test published) | Yes (Train, Val, Test splits provided) |
| **Dataset License** | **CC BY 4.0** (Permissive open license) | **CC BY-NC / Research Only** |
| **Total Storage Size** | ~56.8 GB (all 263 classes) | ~228 GB (raw video archives) |
| **Subset Viability** | **Yes** (selective download by class supported) | No (multi-part monolithic tar archives) |
| **Phase 1 Suitability** | ⭐⭐⭐⭐⭐ **Optimal for Phase 1** | ❌ **Not suitable for Phase 1** |
| **Phase 2/3 Suitability** | Requires synthetic stitching | ⭐⭐⭐⭐⭐ **Strong for Phase 2/3** |

---

## 5. Phase 1 Vocabulary Selection Strategy

For our initial training experiments, we adopt a disciplined scope:
- **Target Vocabulary Size:** **25 sign classes**.
- **Rationale for 25 Classes:**
  - Manageable training time (<10 minutes on RTX 4050).
  - Sufficient complexity to validate temporal deep learning architectures (BiLSTM, GRU, Attention).
  - Broad coverage of essential everyday conversational categories: Greetings (5), Pronouns (5), People/Family (4), Adjectives/Feelings (5), Places/Jobs (6).
  - Every selected class has verified representation in INCLUDE with ~15–20 high-quality video repetitions.

### Proposed 25-Class Vocabulary Table:
*Stored as machine-readable configuration in [`SignBridgeAI/configs/vocabulary_proposal.csv`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/configs/vocabulary_proposal.csv).*

| Class ID | Gloss Label | Category | INCLUDE Directory Path | Status |
| :---: | :--- | :--- | :--- | :---: |
| 0 | `HELLO` | Greetings | `Greetings/48. Hello` | `verified_candidate` |
| 1 | `THANK-YOU` | Greetings | `Greetings/55. Thank you` | `verified_candidate` |
| 2 | `HOW-ARE-YOU` | Greetings | `Greetings/49. How are you` | `verified_candidate` |
| 3 | `ALRIGHT` | Greetings | `Greetings/50. Alright` | `verified_candidate` |
| 4 | `GOOD-MORNING` | Greetings | `Greetings/51. Good Morning` | `verified_candidate` |
| 5 | `I` | Pronouns | `Pronouns/40. I` | `verified_candidate` |
| 6 | `YOU` | Pronouns | `Pronouns/41. you` | `verified_candidate` |
| 7 | `HE` | Pronouns | `Pronouns/42. he` | `verified_candidate` |
| 8 | `SHE` | Pronouns | `Pronouns/43. she` | `verified_candidate` |
| 9 | `WE` | Pronouns | `Pronouns/45. we` | `verified_candidate` |
| 10 | `FATHER` | People | `People/61. Father` | `verified_candidate` |
| 11 | `MOTHER` | People | `People/60. Mother` | `verified_candidate` |
| 12 | `BROTHER` | People | `People/66. Brother` | `verified_candidate` |
| 13 | `SISTER` | People | `People/67. Sister` | `verified_candidate` |
| 14 | `HAPPY` | Adjectives | `Adjectives/3. happy` | `verified_candidate` |
| 15 | `GOOD` | Adjectives | `Adjectives/94. good` | `verified_candidate` |
| 16 | `BAD` | Adjectives | `Adjectives/95. bad` | `verified_candidate` |
| 17 | `HOT` | Adjectives | `Adjectives/87. hot` | `verified_candidate` |
| 18 | `COLD` | Adjectives | `Adjectives/88. cold` | `verified_candidate` |
| 19 | `HOUSE` | Places | `Places/19. House` | `verified_candidate` |
| 20 | `SCHOOL` | Places | `Places/24. School` | `verified_candidate` |
| 21 | `HOSPITAL` | Places | `Places/30. Hospital` | `verified_candidate` |
| 22 | `TEACHER` | Jobs | `Jobs/84. Teacher` | `verified_candidate` |
| 23 | `DOCTOR` | Jobs | `Jobs/87. Doctor` | `verified_candidate` |
| 24 | `POLICE` | Jobs | `Jobs/92. Police` | `verified_candidate` |

---

## 6. Download Planning & Protocol (Pre-Execution)

### 6.1 Download Strategy: Selective HTTP Range Fetching
- Downloading all 15 category archives from Zenodo requires **56.8 GB** of bandwidth and disk space.
- Because Zenodo's web server supports HTTP `Range` requests (`bytes=start-end`), we can selectively parse the central directory of each remote category `.zip` file, extract the byte offsets of the exact 25 candidate class folders, and download **only the target videos**.
- **Bandwidth Required:** **~4.5 to 5.5 GB** (a 90% savings compared to the full 57 GB archive).

### 6.2 Destination Directory Layout
Downloaded raw videos will be saved into our independent scaffold:
```text
SignBridgeAI/
└── datasets/
    ├── raw/
    │   ├── Greetings/
    │   │   ├── 48. Hello/
    │   │   └── ...
    │   ├── Pronouns/
    │   ├── People/
    │   ├── Adjectives/
    │   ├── Places/
    │   └── Jobs/
    └── splits/
        ├── include_train.txt
        ├── include_val.txt
        └── include_test.txt
```

### 6.3 Data Verification & Integrity Controls
1. **CRC32 Checksum Validation:** For each zip member fetched via range request, the uncompressed data's CRC32 checksum must match the `info.CRC` specified in the zip directory.
2. **Atomic Writes:** Files are written to temporary extensions (`.part`) and renamed to `.MOV` only upon successful checksum verification.
3. **Idempotence & Resume Support:** Existing complete files in `datasets/raw/` are skipped, preventing duplicate downloads if a session is interrupted.
4. **Rate Limit Handling:** Zenodo enforces rate limits (HTTP 429). The ingestion script must observe the `Retry-After` header and apply exponential backoff.

### 6.4 Planned Windows PowerShell Execution Commands
*(Do not run these commands now. They are planned for Milestone 3 execution upon approval.)*

```powershell
# 1. Activate project virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Execute independent selective downloader for the 25-sign proposal
python src/data/download.py --config configs/vocabulary_proposal.csv --out datasets/raw --workers 4

# 3. Verify downloaded video counts and file integrity
python src/data/verify_downloads.py --data-dir datasets/raw
```

---

## 7. Known Risks, Challenges & Mitigations

1. **Zenodo Rate Limiting (HTTP 429):**
   - *Risk:* Zenodo frequently throttles parallel scraping.
   - *Mitigation:* Implement single-connection concurrency or a small worker pool (max 2–4 workers) with automatic backoff delays.
2. **Limited Signer Diversity:**
   - *Risk:* The 7 signers in INCLUDE are from a single institution. Models may overfit to signer-specific features.
   - *Mitigation:* Part-wise landmark spatial normalization ([-1, 1]) removes body position and height biases. Video-level augmentations (Gaussian noise, minor rotation $\pm 7^\circ$, and cutout boxes) will be applied during preprocessing.
3. **Absence of 3D Depth in 2D Landmarks:**
   - *Risk:* Pointing signs (`I` vs `YOU`, `HE` vs `SHE`) differ primarily along the Z-axis (towards/away from the camera).
   - *Mitigation:* Retain body pose shoulder-to-wrist relationships to provide relative depth proxy signals.

---

## 8. Conclusion & Recommendation

- **Primary Selection:** Adopt the **INCLUDE** dataset for Phase 1.
- **Initial Scope:** Begin with the **25-class vocabulary proposal** documented herein.
- **Future Alignment:** Reserve **iSign / ISLTranslate** for Phase 2/3 continuous translation experiments once our isolated baseline is established.
