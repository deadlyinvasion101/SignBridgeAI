# SignBridge AI — Milestone 3: Data Ingestion & Split Management

**Milestone Documentation**  
*Document Version:* 1.0.0  
*Date:* November 2026  
*Status:* Code Implemented, Tested & Verified (Ready for Execution)

---

## 1. Overview & Objective

Following the research and verification conducted in Milestone 2, **Milestone 3** delivers the complete data ingestion and split management engine for **SignBridge AI**.

The primary challenge addressed in this milestone is **bandwidth and storage efficiency**:
- The official INCLUDE dataset consists of 15 monolithic `.zip` archives on Zenodo totaling **~56.8 GB**.
- Our Phase 1 pilot requires only **25 isolated sign classes** (~4.5 GB of raw video).
- Downloading the entire 57 GB archive would exhaust local storage, incur heavy bandwidth costs, and trigger severe rate-limiting.

To resolve this, we designed an **independent selective ingestion pipeline** utilizing HTTP Range Requests (RFC 7233) to stream individual files directly from remote zip archives.

---

## 2. Implemented Modules

```text
SignBridgeAI/
├── configs/
│   └── pilot25.yaml                 # Master configuration for 25-sign pilot experiment
├── src/
│   └── data/
│       ├── __init__.py              # Data package exports
│       ├── download.py              # Selective HTTP range-request downloader
│       ├── splits.py                # Official split parser and manifest generator
│       └── verify_dataset.py        # Video integrity and class distribution verifier
├── tests/
│   └── test_data_ingest.py          # Pytest unit tests for ingestion logic (5/5 passing)
└── docs/
    └── milestone3_data_ingestion.md # This documentation
```

---

## 3. Architecture Deep-Dive

### 3.1 Selective Ingestion Engine (`src/data/download.py`)
1. **Zenodo Catalog Discovery:** Queries `https://zenodo.org/api/records/4010759` to retrieve the active URLs and byte sizes for all category zip archives.
2. **Virtual Zip Seeking (`RemoteZipStream`):** Implements a seekable, read-only Python `io.RawIOBase` stream that translates Python `seek()` and `read()` calls into standard HTTP `Range: bytes={start}-{end}` headers. This allows the standard library `zipfile.ZipFile` module to parse the remote zip **Central Directory** (located at the end of the remote zip) by downloading only ~1–2 MB of metadata per category.
3. **Target Class Mapping:** Compares every entry in the remote central directory against our 25 target classes in `pilot25.yaml`.
4. **Member Byte-Range Extraction:** For each matched video, computes its exact start and end byte offsets within the remote zip file, pulls the compressed stream in a single request, decompresses the payload, and verifies the **CRC32 checksum** against `info.CRC`.
5. **Atomic Writing & Resilience:** Downloads are written to `.part` files and renamed atomically only upon CRC32 verification. Existing files are skipped, making the script completely safe to resume if interrupted.
6. **Rate-Limit Handling:** Coordinates across worker threads using a shared mutex and obeys Zenodo's `Retry-After` header when HTTP 429 status codes occur.

### 3.2 Split Manager & Manifest Generator (`src/data/splits.py`)
1. **Official Splits Parser:** Reads AI4Bharat's official split text files (`include_train.txt`, `include_val.txt`, `include_test.txt`).
2. **Directory Matching:** Maps each video file in `datasets/raw/` to its corresponding class ID, gloss, semantic category, and official split designation.
3. **Stratified Validation Balancing:**
   - *Issue Identified in Research:* In AI4Bharat's general `include_val.txt`, several classes lack validation clips because the original paper used an 80/20 train/test split before publishing a val list.
   - *Solution:* If any of our 25 classes has 0 official validation samples, `splits.py` moves a stratified 15% from that class's training split into validation (using a fixed random seed for reproducibility), while keeping the official test split **100% untouched**.
4. **Manifest Generation:** Outputs `datasets/metadata/manifest.csv` with columns:
   `file, class_id, label, gloss, category, split`.

### 3.3 Dataset Health & Verification Tool (`src/data/verify_dataset.py`)
- Audits downloaded videos in `datasets/raw/`.
- Verifies that file sizes are non-zero.
- Uses OpenCV (`cv2.VideoCapture`) to inspect container integrity, width, height, FPS, frame counts, and duration.
- Reports class-by-class sample counts and split distributions in JSON format (`datasets/metadata/dataset_health.json`).

---

## 4. Test Verification & Code Health

The data ingestion pipeline includes unit tests in [`tests/test_data_ingest.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/tests/test_data_ingest.py):
- `test_normalize_path`: Validates case-, slash-, and separator-insensitive path logic.
- `test_load_target_classes_yaml`: Validates YAML parsing and class extraction.
- `test_load_target_classes_csv`: Validates CSV fallback parsing.
- `test_match_video_to_class`: Validates mapping of arbitrary directory paths to target classes.
- `test_inspect_video_file_nonexistent`: Validates graceful error handling for missing files.

**Test Run Results:**
```text
tests/test_data_ingest.py::test_normalize_path PASSED
tests/test_data_ingest.py::test_load_target_classes_yaml PASSED
tests/test_data_ingest.py::test_load_target_classes_csv PASSED
tests/test_data_ingest.py::test_match_video_to_class PASSED
tests/test_data_ingest.py::test_inspect_video_file_nonexistent PASSED
============================== 5 passed in 0.25s ==============================
```

---

## 5. Execution Instructions (When Ready to Download)

When you are ready to initiate the video download, run the following commands in Windows PowerShell:

```powershell
# 1. Activate your virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run dry-run to verify target mappings (no network download)
python src/data/download.py --config configs/pilot25.yaml --dry-run

# 3. Execute the selective download (fetches only the 25 classes: ~4.5 GB total)
python src/data/download.py --config configs/pilot25.yaml --out datasets/raw --workers 2

# 4. Generate the dataset split manifest
python src/data/splits.py --config configs/pilot25.yaml --raw-dir datasets/raw --splits-dir datasets/splits

# 5. Verify the health and readability of all downloaded videos
python src/data/verify_dataset.py --manifest datasets/metadata/manifest.csv --raw-dir datasets/raw
```
