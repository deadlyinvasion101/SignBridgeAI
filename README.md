# SignBridge AI

**Real-Time Indian Sign Language (ISL) Recognition and Translation Using Deep Learning**

SignBridge AI is a local, privacy-preserving Indian Sign Language recognition and English translation platform built with **PyTorch**, **MediaPipe Tasks**, **OpenCV**, **Streamlit**, and **WebRTC** (*Midnight Signal 2.0*). It processes webcam streams and uploaded clips strictly in memory (zero video frames written to disk) on consumer hardware (NVIDIA RTX 4050 CUDA acceleration with CPU fallback).

---

## Application Preview

<p align="center">
  <img src="docs/report_assets/01_overview_hero.jpg" alt="SignBridge AI Overview Dashboard" width="49%" />
  <img src="docs/report_assets/04_live_translate_phase1.jpg" alt="Live Translate Phase 1 Word Signs" width="49%" />
</p>
<p align="center">
  <img src="docs/report_assets/06_live_translate_phase2.jpg" alt="Live Translate Phase 2 Fingerspelling" width="49%" />
  <img src="docs/report_assets/05_model_evaluation_phase1.png" alt="Model Evaluation and Confusion Matrix" width="49%" />
</p>

---

## Key Capabilities & Scope Transparency

### 1. Phase 1 — Isolated Word-Sign Recognition (**Operational**)
- **Vocabulary:** 25 everyday ISL signs across 6 categories (`Greetings`, `Pronouns`, `People`, `Adjectives`, `Places`, `Jobs`) curated from **INCLUDE Pilot25** (`498` videos: `358` train, `45` validation, `95` held-out test).
- **Kinematics Pipeline:** Extracts `54` 2D MediaPipe landmarks per frame (`12` upper-body Pose `11–22` + `21` Left Hand + `21` Right Hand = `108`-D), applies part-wise `[-1, 1]` min-max scaling, and resamples at canonical `15.0 FPS` to `64` frames.
- **Model & Live Stabilization:** 2-layer Bidirectional LSTM with Additive Attention (`BiLSTMAttention`, `2,530,801` parameters) paired with a dual-gated `TemporalDebouncer` (`conf >= 0.65`, Top-1/Top-2 `margin >= 0.15`, `3` consecutive matching evaluations, `10`-frame neutral cooldown re-arming).

### 2. Phase 2 — Alphabet & Numeral Fingerspelling (**Experimental Baseline**)
- **Dataset & Classes:** Built on **ISLAN** (`362` files, `6` signers): `34` static classes (`1–10` and `A–I, K–Y`) via lightweight `AlphabetMLP` (`21,122` parameters) plus dynamic `J` and `Z` trajectory classification via Dynamic Time Warping (DTW).
- **Features & Guards:** `128`-D vector (`126` wrist-normalized coordinates + `2` hand-presence masks), `NO_HAND` short-circuit guard, 4-of-5 frame consensus filter (`>= 0.50`), explicit character commit/repeat re-arming (`Add Character`, `Re-arm Repeat`, `Finish Word`, `Undo`, optional auto-commit), and Step 2B wrist-canonical alignment (`canonical_v2`).
- **Documented Data Constraints:** Digit `0` is not present in ISLAN (`logit 0` maps to numeral `10`), and ISLAN Signer 6 contains only letters (zero Signer-6 numerals).

### 3. Phase 3 — Offline SOV-to-English Translation & Post-Inference UX
- **Grammar Assembly:** Converts Subject–Object–Verb (SOV) ISL gloss tokens and fingerspelled entities into fluent English offline via `GlossToEnglishTranslator` (`1.8 s` clause pause segmentation), with optional Groq API enhancement when configured in `.env`.
- **WebRTC Ergonomics:** Background camera callbacks run inference on unflipped frames and apply horizontal preview mirroring strictly post-inference, syncing UI snapshots via lock-protected `500 ms` / `1000 ms` `@st.fragment` blocks.

---

## Verified Quantitative Benchmarks

| Engine / Split | Top-1 Acc. | Top-3 Acc. | Macro F1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Phase 1 `BiLSTMAttention`** (INCLUDE 95-clip test) | **93.68%** (`89/95`) | **98.95%** (`94/95`) | **0.9336** | Macro Prec `0.95`, Macro Rec `0.94`; `20/25` classes `1.00` F1; Best Val `97.78%` (Ep. 11) |
| **Phase 2 Baseline `AlphabetMLP`** (Val S5 / Test S6) | `70.69%` / `58.33%` | `86.21%` / `87.50%` | `0.6265` / `0.4861` | Static letters (`48` Signer-6 samples); sensitive to wrist rotation |
| **Phase 2 Candidate `canonical_v2`** (Val S5 / Test S6) | **82.76%** / **91.67%** | **91.38%** / **100.0%** | **0.7768** / **0.8889** | `+33.34 pp` Signer-6 gain via wrist-canonical orientation |
| **Phase 2 Dynamic DTW (`J`, `Z`)** (Val S5 / Test S6) | `100%` (`2/2`) / `50.0%` (`1/2`) | — | — | Exploratory trajectory matching with manual confirmation |

<p align="center">
  <img src="docs/report_assets/fig_1_1_architecture.png" alt="SignBridge AI Four-Layer System Architecture" width="49%" />
  <img src="docs/report_assets/confusion_matrix_p1.png" alt="Phase 1 25-Class Confusion Matrix" width="49%" />
</p>

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend / Web UI** | Python `3.12+`, `streamlit>=1.40.0`, `streamlit-webrtc>=0.79.0`, `PyAV` (`av`), Midnight Signal 2.0 CSS (`WCAG 2.2 AA` tokens, ARIA live announcer), Lucide SVGs, Vanta.js (`Three.js r134`), GSAP 3 |
| **Backend / Deep Learning** | `torch>=2.4.0`, `torchvision>=0.19.0`, `torchaudio>=2.4.0` (CUDA 12.4 / CPU), `BiLSTMAttention`, `AlphabetMLP`, DTW |
| **Vision & Features** | `mediapipe>=0.10.14` (`hand_landmarker.task`, `pose_landmarker_full.task`), `opencv-python>=4.10.0`, `numpy>=1.26.0`, `pandas>=2.2.0` |
| **NLP, Config & Quality** | Rule-based SOV `GlossToEnglishTranslator`, `scikit-learn>=1.5.0`, `sentence-transformers>=3.0.0`, `PyYAML>=6.0.1`, `python-dotenv>=1.0.0`, `matplotlib>=3.9.0`, `pytest>=8.2.0` |

---

## Repository Structure

```text
SignBridgeAI/
├── app/                      # Midnight Signal 2.0 Streamlit web application
│   ├── app.py                # Main shell, routing & cached loaders
│   ├── components/           # Design tokens, cards, feedback (ARIA), motion, shell
│   ├── styles/               # midnight_signal.css
│   └── views/                # Overview, Live Translate, Upload Video, History, Model Eval, Settings
├── configs/                  # Experiment configs (pilot25.yaml, default.yaml, vocabulary.csv)
├── datasets/                 # Metadata registers, splits & continuous/pilot governance schemas (raw video excluded)
├── docs/                     # Project-1 Report PDF, Progress Diaries, architecture, audits & report assets
├── models/mediapipe/         # Local MediaPipe Pose & Hand Task landmarker bundles
├── scripts/                  # Training, evaluation, preprocessing & dataset audit utilities
├── src/                      # Core ML modules
│   ├── alphabet/             # Phase 2 AlphabetMLP, guarded inference, labels & session buffer
│   ├── continuous_translation/ # Experimental continuous ISL scripts
│   ├── conversational/       # Dataset license governance (v2_p12_12_1), Stage A research & pilot intake
│   ├── data/                 # Dataset loading & stratified splits
│   ├── evaluation/           # Held-out metrics & confusion reports
│   ├── features/             # 108-D Phase 1 & 128-D canonicalized Phase 2 landmark extractors
│   ├── inference/            # Phase 1 recognizer, TemporalDebouncer & video processor
│   ├── models/               # BiLSTMAttention, GRU, AdditiveAttention, ONNX export
│   ├── sign_clip/            # Experimental contrastive alignment modules
│   └── translation/          # Offline SOV GlossToEnglishTranslator
└── tests/                    # Automated unit, lifecycle, governance & UI test suite
```

---

## Quickstart (Local Setup)

1. **Create a Python 3.12+ virtual environment:**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install PyTorch (with CUDA 12.4 if using an NVIDIA GPU) and project dependencies:**
   ```powershell
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```
3. **Optional environment configuration:**
   Copy `.env.example` to `.env` if you want optional Groq cloud translation fallback (offline translation works without `.env`).
4. **Place local checkpoints (not tracked in Git due to file size):**
   Put `best.pt` under `checkpoints/` and Phase 2 weights under `checkpoints/phase2_alphabet/` (see [`docs/APP_USER_GUIDE.md`](docs/APP_USER_GUIDE.md)).
5. **Run the web application:**
   ```powershell
   streamlit run app/app.py
   ```
6. **Run the automated test suite:**
   ```powershell
   python -m pytest tests -q
   ```

---

## Cloud Hosting (Hugging Face Spaces — Zero Local Setup)

To host a public browser URL that anyone can open from any PC without installing Python:

1. Push the latest `main` branch to GitHub (`git push`) so `checkpoints/best.pt` is available to the container build.
2. Create a new **Docker (Blank)** Space on [huggingface.co/new-space](https://huggingface.co/new-space) (e.g., `deadlyinvasion101/SignBridgeAI`).
3. Run the bundled deployment helper to push the lean `<10 MB`-per-file Space bundle:
   ```powershell
   python scripts/deploy_hf_space.py <hf-username>/<space-name> --push
   ```
   *(On HF Spaces, `Dockerfile` installs CPU PyTorch, fetches `checkpoints/best.pt`, and launches Streamlit on port `7860`.)*

---

## Research & Future Work

- **Continuous ISL Recognition (Stage A Masked BiGRU-CTC):** Experimental models on **ISL-CSLTR** & **ISLVT** remain in offline research (`~84.7%–89.2%` CSLTR TER and `~100%` unseen-signer ISLVT TER) pending larger multi-signer continuous supervision.
- **Dataset Governance & Native Pilot Readiness:** Cross-dataset license/provenance validation (`v2_p12_12_1` with `7` overlapping `ISL-FS-Dense`/`iSign` videos quarantined) and a `50`-prompt native-signer recording protocol & intake validator ([`docs/p12_14_native_pilot_pack`](docs/p12_14_native_pilot_pack)) are prepared awaiting institutional approval (`0` participants recorded to date).

---

## Project Credits

- **Authors:** Shivam Choudhary (`EN23CS301961`), Shruti Agrawal (`EN23CS301997`)
- **Project Guide:** Prof. Kamini Vishwakarma (Department of Computer Science & Engineering, Medicaps University, Indore)
- **Full Documentation:** [`docs/SignBridgeAI_Project_Report.pdf`](docs/SignBridgeAI_Project_Report.pdf) & [`docs/progress_diary/`](docs/progress_diary)

## Acknowledgements & Dataset Licenses

- **INCLUDE** (Sridhar et al., ACM Multimedia 2020) — used under **CC BY 4.0**.
- **ISLAN** — used for Phase 2 static/dynamic alphanumeric evaluation under its public **CC BY 4.0** terms.
- External continuous corpora metadata (**ISL-CSLTR**, **ISLVT**, **ISL-FS-Dense**, **iSign**, **GloSL-ISL**) are governed individually in the provenance register inside `datasets/metadata/`. Raw video assets and large trained checkpoints are excluded from Git tracking.
