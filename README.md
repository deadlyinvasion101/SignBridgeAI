# SignBridge AI

**Real-Time Indian Sign Language Recognition and Translation Using Deep Learning**

---

## Description

SignBridge AI is an independent deep learning project that recognises Indian Sign
Language (ISL) gestures from video — either a live webcam stream or a recorded
clip — and translates them into English text. The system extracts body and hand
landmarks from each video frame, feeds the resulting feature sequences into a
temporal neural network, and predicts which sign is being performed.

The project is being developed from scratch as a learning and research exercise.
No pretrained weights, training data, or pipeline code are copied from any
existing repository. All results reported in this README are measured by us on
our own experiments; nothing is claimed until it is verified.

---

## Problem Statement

Indian Sign Language is the primary language of communication for millions of
deaf and hard-of-hearing people in India. However, fluent ISL users are a
minority of the general population, creating a persistent communication barrier
in education, healthcare, public services, and daily life.

Automated, real-time ISL recognition can help bridge this gap. Current solutions
are either limited in vocabulary, depend on specialised hardware (depth cameras,
gloves), or are not designed for real-time use. SignBridge AI aims to provide an
accessible, software-only system that works with an ordinary webcam.

---

## Project Objectives

| # | Objective | Status |
|---|-----------|--------|
| 1 | Build an end-to-end isolated ISL sign recognition pipeline (video → landmarks → model → predicted sign). | 🔲 Planned |
| 2 | Experiment with multiple model architectures (MLP, LSTM, GRU, BiLSTM, Attention) and compare them fairly. | 🔲 Planned |
| 3 | Achieve measurable accuracy on a held-out test set and report it honestly. | 🔲 Planned |
| 4 | Extend to continuous sign recognition (segmenting a stream of signs). | 🔲 Future |
| 5 | Add gloss-to-English translation using an LLM or rule-based approach. | 🔲 Future |
| 6 | Build a simple web or desktop application for real-time demonstration. | 🔲 Future |

---

## Proposed System Architecture

```
┌──────────────┐
│  Video Input │  Webcam stream or recorded video file
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Frame Sample │  Extract frames at a fixed rate (e.g. 15 fps)
└──────┬───────┘
       │
       ▼
┌──────────────────┐
│ Landmark Extract │  MediaPipe Hands + Pose → (x, y) coordinates
└──────┬───────────┘
       │
       ▼
┌──────────────────────┐
│ Feature Preprocessing│  Normalise, flatten, resample to fixed length
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│ Temporal DL Model    │  LSTM / BiLSTM / GRU / Attention classifier
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│ Sign Prediction      │  Predicted ISL gloss label + confidence score
└──────┬───────────────┘
       │  (future)
       ▼
┌──────────────────────┐
│ English Translation  │  LLM or rule-based sentence generation
└──────────────────────┘
```

A detailed architecture document is maintained at [`docs/architecture.md`](docs/architecture.md).

---

## Planned Technologies

| Category | Tool / Library | Purpose |
|----------|---------------|---------|
| Language | Python 3.12+ | Primary development language |
| Deep Learning | PyTorch (CUDA) | Model definition, training, inference |
| Vision | MediaPipe | Hand and body landmark extraction |
| Video I/O | OpenCV | Reading video frames, webcam capture |
| Data | NumPy, Pandas | Array operations, tabular metadata |
| ML Utilities | Scikit-learn | Metrics (accuracy, F1, confusion matrix) |
| Visualisation | Matplotlib | Training curves, confusion matrices |
| Configuration | PyYAML | Experiment configuration files |
| Testing | pytest | Unit and integration tests |
| Progress | tqdm | Progress bars for long-running loops |

**Hardware target:** NVIDIA RTX 4050 GPU, 16 GB system RAM, Windows.

---

## Project Development Milestones

### Milestone 1 — Project Scaffold ✅
- Directory structure, README, .gitignore, requirements.txt, initial config,
  architecture documentation.

### Milestone 2 — Dataset Acquisition & Exploration (Planned)
- Select and download an ISL video dataset (e.g. INCLUDE).
- Explore video properties (resolution, frame rate, duration).
- Define the initial vocabulary (sign subset).
- Create train / validation / test splits.

### Milestone 3 — Landmark Extraction & Preprocessing (Planned)
- Extract MediaPipe landmarks from every video.
- Normalise and flatten into per-frame feature vectors.
- Resample sequences to a fixed temporal length.
- Save processed features as `.npy` files.
- Augmentation strategy (noise, rotation, cutout).

### Milestone 4 — Model Development & Training (Planned)
- Implement baseline models (MLP, LSTM, GRU).
- Implement stronger models (BiLSTM, BiLSTM + Attention).
- Train on GPU with logging and checkpointing.
- Compare architectures on the validation set.

### Milestone 5 — Evaluation & Analysis (Planned)
- Evaluate the best model on the held-out test set.
- Generate per-class reports, confusion matrices, and training curves.
- Document all findings honestly.

### Milestone 6 — Inference & Application (Planned)
- Real-time webcam inference pipeline.
- Simple web or desktop UI.

### Milestone 7 — Continuous Recognition & Translation (Future)
- Sign segmentation from continuous video streams.
- Gloss sequence to English sentence translation.

---

## Current Development Status

| Component | Status |
|-----------|--------|
| Project structure | ✅ Created |
| Documentation | ✅ Initial version |
| Configuration | ✅ Sample config |
| Dataset | 🔲 Not yet acquired |
| Preprocessing | 🔲 Not started |
| Model training | 🔲 Not started |
| Evaluation | 🔲 Not started |
| Application | 🔲 Not started |
| Translation | 🔲 Not started |

---

## Future Scope

- **Larger vocabularies:** Scale from a small pilot set to hundreds of signs.
- **Facial expression features:** ISL uses eyebrow raises, mouth shapes, and
  head nods for grammar; incorporating face landmarks could improve accuracy.
- **Depth and 3D landmarks:** Reduce ambiguity for signs that differ only in
  the direction of pointing (toward vs. away from the signer).
- **Transformer-based architectures:** Explore Vision Transformers or temporal
  Transformers for sequence classification.
- **On-device deployment:** Export to ONNX or TFLite for mobile / edge use.
- **Multilingual output:** Translate ISL glosses into Hindi and other Indian
  languages, not only English.

---

## License

To be decided.

---

## Acknowledgements

This project is developed independently for educational and research purposes.
The INCLUDE dataset (Sridhar et al., ACM Multimedia 2020) is used under its
CC BY 4.0 license when applicable.
