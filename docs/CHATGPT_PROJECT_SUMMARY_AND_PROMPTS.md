# SignBridge AI — ChatGPT Project Context & Prompting Guide

> **Purpose:** Paste this file directly into ChatGPT to provide complete context on the SignBridge AI project, its current status, architecture, and to continue development or generate reports.

---

## 1. Project Overview & Identity

* **Project Name:** SignBridge AI (Real-Time Indian Sign Language Recognition & Translation)
* **Goal:** A modular, end-to-end deep learning system that recognizes isolated Indian Sign Language (ISL) gestures from video/webcam and translates them into fluent, grammatically correct English sentences.
* **Current Phase:** Phase 1 (Isolated Recognition) & Phase 3 (Gloss Translation) Completed; Phase 2 (Continuous Signing Stream Segmentation) Planned.
* **Hardware & Runtime:**
  * **OS:** Windows 11
  * **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB VRAM)
  * **CUDA:** 12.4 with PyTorch 2.6.0 (`cu124`)
  * **Python:** 3.13.17 in isolated virtual environment (`SignBridgeAI/.venv`)

---

## 2. Dataset & Features Specification

* **Dataset Source:** AI4Bharat INCLUDE Dataset (ACM Multimedia 2020; CC BY 4.0).
* **Vocabulary Scale:** Pilot 25 classes across 6 semantic domains:
  * *Greetings (5):* Hello, Thank you, How are you, Alright, Good Morning
  * *Pronouns (5):* I, You, He, She, We
  * *People (4):* Father, Mother, Brother, Sister
  * *Adjectives (5):* Happy, Good, Bad, Hot, Cold
  * *Places (3):* House, School, Hospital
  * *Jobs (3):* Teacher, Doctor, Police
* **Samples Partition:**
  * Total videos: 498 `.MOV` / `.MP4` files
  * Train set: 358 videos (71.9%)
  * Validation set: 45 videos (9.0%)
  * Held-out Test set: 95 videos (19.1%)
* **Feature Representation (MediaPipe Tasks Vision):**
  * 12 upper-body joints (MediaPipe pose indices 11–22)
  * 21 left hand joints + 21 right hand joints
  * Total joints: $54 \times 2\text{ coordinates } (x, y) = \mathbf{108}\text{ features per frame}$
  * Normalized to $[-1, 1]$ per detected part; missing hands zero-padded.
  * Resampled to uniform temporal length of **64 time steps** $\rightarrow$ tensor shape $(64, 108)$.

---

## 3. Deep Learning Architecture & Training

* **Architecture:** Bidirectional LSTM with Bahdanau Additive Temporal Attention
  * Input: `(Batch, 64, 108)` $\rightarrow$ `LayerNorm(108)`
  * Backbone: 2-layer `BiLSTM(hidden_size=256, dropout=0.3)` $\rightarrow$ output `(Batch, 64, 512)`
  * Pooling: `AdditiveAttention` computing dynamic weights $\alpha_t \in [0, 1]$ over 64 frames $\rightarrow$ context vector `(Batch, 512)`
  * Head: `Linear(512, 256)` $\rightarrow$ `BatchNorm1d(256)` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(0.5)` $\rightarrow$ `Linear(256, 25)`
  * Total Trainable Parameters: **2,525,209**
* **Training Dynamics:**
  * Optimizer: `AdamW(lr=1e-3, weight_decay=0.01)`
  * Loss: `CrossEntropyLoss(label_smoothing=0.05)`
  * Scheduler: `ReduceLROnPlateau(factor=0.5, patience=5)`
  * Early Stopping: Patience 15 epochs
  * **GPU Training Time:** **9.4 seconds** for 26 epochs on RTX 4050 GPU!

---

## 4. Benchmark Performance on 95 Unseen Test Videos

| Metric | Score | Note |
| :--- | :---: | :--- |
| **Top-1 Test Accuracy** | **93.68%** | **89 / 95** unseen test videos correctly classified |
| **Top-3 Test Accuracy** | **98.95%** | **94 / 95** test videos had true sign in top 3 |
| **Peak Validation Accuracy** | **97.78%** | Achieved at Epoch 11 |
| **Macro Precision** | **0.95** | High precision across all 25 classes |
| **Macro Recall** | **0.94** | Minimal false negatives |
| **Macro F1-Score** | **0.93** | High harmonic balance |

*18 out of 25 classes achieved a perfect 1.00 Precision and Recall!*

---

## 5. Repository Directory Layout

```
SignBridgeAI/
├── .venv/                         # Python 3.13 virtual environment (PyTorch cu124, OpenCV, MediaPipe)
├── configs/
│   ├── pilot25.yaml               # Master experiment configuration
│   └── vocabulary_proposal.csv    # 25-class semantic taxonomy
├── datasets/
│   ├── raw/                       # 498 original video recordings
│   ├── processed/pilot25/         # 498 normalized .npy landmark feature files (64, 108)
│   ├── metadata/
│   │   ├── manifest.csv           # Master raw split manifest (358 train, 45 val, 95 test)
│   │   ├── manifest_features.csv  # Processed feature manifest
│   │   └── dataset_health.json    # Integrity audit report (0 missing, 0 corrupt)
│   └── splits/                    # INCLUDE official split lists
├── checkpoints/
│   ├── bilstm_best.pt             # Trained PyTorch checkpoint (best val acc 97.78%)
│   ├── best.pt                    # Duplicate convenience checkpoint
│   └── bilstm_model.onnx          # Optional ONNX export
├── logs/
│   ├── training_history.csv       # Per-epoch loss/accuracy metrics
│   ├── training_curves.png        # Training & validation progression plot
│   ├── confusion_matrix.png       # 25x25 test confusion matrix image
│   └── test_evaluation_report.json# Per-class precision, recall, support metrics
├── src/
│   ├── data/
│   │   ├── download.py            # Selective HTTP Range video downloader
│   │   ├── splits.py              # Stratified split manager
│   │   ├── dataset.py             # PyTorch Dataset & DataLoader with in-memory caching
│   │   └── verify_dataset.py      # Dataset validation script
│   ├── features/
│   │   ├── processor.py           # 108-D vector builder & linear resampling
│   │   ├── landmarks.py           # MediaPipe Tasks vision wrapper
│   │   ├── augment.py             # Coordinate jitter, scaling, and frame dropout
│   │   └── extract_landmarks.py   # Multi-process video-to-skeleton extractor
│   ├── models/
│   │   ├── attention.py           # Additive Attention module
│   │   ├── bilstm_attention.py    # Main 2-layer BiLSTM + Attention network
│   │   ├── gru.py                 # GRU baseline
│   │   ├── __init__.py            # Model factory
│   │   └── export_onnx.py         # ONNX exporter
│   ├── training/
│   │   └── train.py               # GPU training pipeline with early stopping
│   ├── evaluation/
│   │   └── evaluate.py            # Test evaluation suite & confusion matrix plotter
│   ├── inference/
│   │   └── predict.py             # Real-time webcam / video recognition engine with HUD
│   └── translation/
│       └── translator.py          # Gloss-to-English translation engine (Rule-based + Groq LLM)
└── tests/                         # 19 passing unit tests
```

---

## 7. Ready-to-Use Prompts for ChatGPT

Copy and paste any of these prompts into ChatGPT:

### Prompt 1: Project Report / Research Paper Writing
> "I have built SignBridge AI, a real-time Indian Sign Language recognition and translation system. The architecture uses MediaPipe (108 coordinates: 12 pose + 42 hands), normalized to [-1, 1], resampled to 64 frames, and classified using a 2-layer BiLSTM (hidden=256) with Bahdanau Additive Attention. It was trained on an NVIDIA RTX 4050 GPU on 25 classes from the INCLUDE dataset, achieving 93.68% Top-1 Test Accuracy and 98.95% Top-3 Accuracy on 95 held-out test videos. Please write an academic-level 'Methodology and Experimental Results' section for my project report, including tables and formal mathematical descriptions of the attention mechanism and feature normalization."

### Prompt 2: Viva / Project Defense Preparation
> "I am presenting my SignBridge AI deep learning project to professors and interviewers. The model is a BiLSTM with Additive Attention trained on an RTX 4050 GPU for 25 ISL classes. Generate the top 15 hardest technical questions they might ask (e.g. why BiLSTM over 3D CNNs, how the attention weights prevent vanishing gradients, handling of signer distance variations, ethics and limitations of isolated vs continuous sign recognition), along with articulate, expert-level answers."

### Prompt 3: Building a Modern Streamlit Web Dashboard
> "Write a complete Streamlit web application for SignBridge AI (`app/app.py`). It should let users: (1) Select any sample video from `datasets/raw/` or upload an MP4, (2) Run inference using our trained `checkpoints/best.pt` model, (3) Display the video alongside the predicted sign label and confidence gauge, (4) Plot the dynamic temporal attention weights across the 64 frames as a line chart to show which frames the model paid attention to, and (5) Display the confusion matrix and evaluation metrics."

### Prompt 4: Expanding to Phase 2 (Continuous Signing Stream Segmentation)
> "SignBridge AI currently recognizes isolated sign gestures. I now want to implement Phase 2: Continuous Signing Stream Segmentation. Please explain the best approaches (e.g., CTC Loss, sliding window with velocity thresholds, or transition frame detectors) to segment a continuous stream of signing into isolated sign glosses, and draft a Python architecture for this pipeline."
