# SignBridge AI — System Architecture

This document describes the planned end-to-end pipeline for SignBridge AI.
Everything below is a **design plan**; the sections marked *(not yet
implemented)* will be built in future milestones.

---

## 1. Pipeline Overview

```
Video Input
    │
    ▼
Frame Sampling (e.g. 15 fps)
    │
    ▼
Landmark Extraction (MediaPipe Hands + Pose)
    │
    ▼
Feature Preprocessing (normalise, flatten, resample to fixed length)
    │
    ▼
Temporal Deep Learning Model (LSTM / BiLSTM / GRU / Attention)
    │
    ▼
ISL Gloss Prediction (predicted sign label + confidence)
    │
    ▼  (future milestone)
English Translation (LLM or rule-based)
```

Each stage is designed as a self-contained module so that individual components
(e.g. the model architecture) can be replaced without rewriting the rest of the
system.

---

## 2. Stage Details

### 2.1 Video Input

**Source:** webcam stream (live) or a pre-recorded video file (`.mp4`, `.avi`,
`.mov`).

**Tool:** OpenCV (`cv2.VideoCapture`).

For isolated sign recognition the input is a short clip containing one sign.
For continuous recognition (future) the input is a longer stream that contains
multiple signs in sequence.

### 2.2 Frame Sampling

Videos in the wild have different frame rates (25, 30, or 60 fps). To ensure
consistent landmark extraction we resample every video to a fixed rate —
initially **15 fps** — by keeping every *n*-th frame.

Lowering the rate also reduces the amount of MediaPipe processing needed.

### 2.3 Landmark Extraction

**Tool:** Google MediaPipe Tasks (Python).

We extract two sets of landmarks per frame:

| Landmark Set | Points | Coordinates |
|---|---|---|
| Upper-body Pose (indices 11–22) | 12 | (x, y) |
| Left Hand | 21 | (x, y) |
| Right Hand | 21 | (x, y) |

**Total per frame:** (12 + 21 + 21) × 2 = **108 values**.

Each landmark is a normalised (x, y) pair in the range [0, 1] relative to the
image dimensions.  When a hand or the pose is not detected in a frame, its
values are set to zero.

### 2.4 Feature Preprocessing

1. **Part-wise normalisation:** Each detected body part (pose, left hand, right
   hand) is independently min-max scaled to [-1, 1] on each axis. This makes
   features invariant to the person's position and distance from the camera.

2. **Flattening:** The three normalised arrays are concatenated into a single
   108-dimensional vector per frame.

3. **Temporal resampling:** The variable-length frame sequence is resampled to
   a fixed length (default 64 frames) using linear interpolation (upsampling
   short clips) or uniform subsampling (downsampling long clips). This produces
   a tensor of shape `(seq_len, 108)` that every model architecture can accept
   as input.

### 2.5 Temporal Deep Learning Model

The core classifier takes a `(batch, seq_len, 108)` tensor and outputs class
logits for the vocabulary of signs.

We plan to implement and compare the following architectures:

| Architecture | Description |
|---|---|
| **MLP** | Flatten the entire sequence into one vector and classify with fully connected layers. Simple baseline, ignores temporal order. |
| **LSTM** | Process frames sequentially with a Long Short-Term Memory network. Captures temporal dependencies in one direction. |
| **GRU** | Gated Recurrent Unit — a lighter alternative to LSTM with fewer parameters. |
| **BiLSTM** | Bidirectional LSTM: reads the sequence forward and backward, so each frame's representation is informed by the full context. |
| **BiLSTM + Attention** | Adds an attention layer that learns which frames are most important for the classification decision, then pools them into a fixed-size context vector. This is the architecture most commonly used in recent sign language recognition literature. |

All models will share the same data pipeline and evaluation code, allowing fair
comparison.

### 2.6 ISL Gloss Prediction

The model outputs a probability distribution over the vocabulary. The sign with
the highest probability is the predicted **gloss** (a written label for the
sign, e.g. "HELLO", "THANK-YOU", "MOTHER").

A confidence threshold (e.g. 50 %) can be applied to discard uncertain
predictions.

### 2.7 English Translation (Future)

Indian Sign Language has its own grammar, which differs from English. A
sequence of glosses like `TOMORROW WE SCHOOL` should become the English
sentence *"Tomorrow we are going to school."*

Planned approaches:

- **LLM-based:** Send the gloss sequence to a large language model (e.g. via
  Groq, Ollama, or OpenAI-compatible API) with a system prompt that describes
  ISL grammar and asks for a natural English sentence.
- **Rule-based fallback:** If no LLM is available, concatenate the glosses with
  spaces as a minimal output.

This component depends on continuous sign recognition (segmenting a stream of
signs) and will be developed in a later milestone.

---

## 3. Key Concepts

### Isolated Sign Recognition vs. Continuous Sign Recognition vs. Translation

These three tasks are often conflated but are fundamentally different:

| Task | Input | Output | Difficulty |
|---|---|---|---|
| **Isolated sign recognition** | A short clip containing exactly **one** sign | The label of that sign (e.g. "HELLO") | Moderate — this is a standard video classification problem. |
| **Continuous sign recognition** | A long clip or live stream containing **multiple signs** in sequence | An ordered list of sign labels (gloss sequence), plus the temporal boundaries of each sign | Hard — requires detecting where one sign ends and the next begins (segmentation) while also classifying each segment. |
| **Sign language translation** | A gloss sequence (or directly from video) | A grammatical sentence in English (or another spoken language) | Very hard — requires understanding ISL grammar (which differs from English) and inserting words the signer omits (articles, copulas). |

**Our initial focus is isolated sign recognition.** This lets us build and
validate the full pipeline (data → features → model → prediction) before
tackling the harder problems.

---

## 4. Data Flow Diagram

```
datasets/raw/              ← Downloaded ISL video clips
        │
        │  scripts: download, organise
        ▼
datasets/metadata/         ← CSV manifests listing every video, its label, and split
        │
        │  src/features/   ← MediaPipe landmark extraction
        ▼
datasets/processed/        ← .npy files (one per video): shape (T, 108)
        │
        │  src/data/       ← PyTorch Dataset & DataLoader
        ▼
   Training Loop           ← src/training/
        │
        ▼
   checkpoints/            ← Saved model weights (.pt)
        │
        │  src/evaluation/ ← Accuracy, F1, confusion matrix
        ▼
      logs/                ← Metrics, plots, reports
        │
        │  src/inference/  ← Real-time or batch prediction
        ▼
      app/                 ← Web or desktop UI (future)
```

---

## 5. Directory Responsibilities

| Directory | Responsibility |
|---|---|
| `src/data/` | Dataset class, data loaders, split utilities |
| `src/features/` | Landmark extraction, feature normalisation, resampling |
| `src/models/` | Model architecture definitions (MLP, LSTM, BiLSTM, etc.) |
| `src/training/` | Training loop, optimiser setup, checkpointing |
| `src/evaluation/` | Metric computation, confusion matrix, classification report |
| `src/inference/` | Load a trained model and predict on new video or webcam |
| `src/translation/` | Gloss-to-English translation (future) |
| `configs/` | YAML experiment configurations |
| `tests/` | Unit and integration tests (pytest) |
| `app/` | End-user application (future) |
| `docs/` | Architecture docs, experiment notes |

---

## 6. Design Principles

1. **Modularity:** Every pipeline stage lives in its own module. Models can be
   swapped by changing one line in the config file.

2. **Reproducibility:** All randomness is seeded. Configurations are saved
   alongside checkpoints so any experiment can be re-run.

3. **Honesty:** No result is reported until it has been measured on data we did
   not train on. Baselines are included for context.

4. **Simplicity first:** Start with the simplest version that works (MLP
   baseline), then add complexity (BiLSTM, attention) only where it helps.

5. **Independence:** This project does not depend on any code or weights from
   the reference repository. The reference is for learning; the implementation
   is our own.
