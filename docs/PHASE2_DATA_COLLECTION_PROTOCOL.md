# SignBridge AI — Phase 2 In-House Data Collection Protocol
## Standard Operating Procedure for Supplemental Indian Sign Language Alphanumeric Capture

**Date:** 2026-11-22  
**Role:** Principal Computer Vision Research Engineer & Human Subjects Protocol Director  
**Project:** SignBridge AI — Phase 2 (SignBridge-Eval & Supplementary Dataset)  

---

## 1. Motivation & Scope

Publicly available ISL datasets are predominantly recorded in controlled studio settings with uniform lighting, plain backdrops, and young adult right-hand-dominant signers. When models trained exclusively on such corpora are deployed to real-world browser webcams, performance drops due to domain shift:
- Cluttered backgrounds (bookshelves, ceiling fans, curtains, windows).
- Variable lighting (backlighting, uneven tungsten/fluorescent indoor light, deep hand shadows).
- Demographic variation (left-handed signers, diverse skin tones, varying palm/finger dimensions).
- Dynamic transition noise and camera jitter.

To ensure SignBridge AI performs with production-grade reliability, this protocol defines an in-house supplemental capture pipeline named **SignBridge-Alphanumeric-Real (SBA-Real)**.

---

## 2. Participant Recruitment & Demographic Distribution

### 2.1 Target Cohort Size
* **Minimum Signer Count:** **12 distinct signers**.
* **Cohort Breakdown:**
  - 8 Right-handed signers.
  - 4 Left-handed signers (mandatory 33% left-handed representation to prevent handedness bias).
  - Demographic balance: Diverse skin tones (Fitzpatrick skin types III through VI), varied palm dimensions (children/teenagers, adult women, adult men).
* **Target Sample Density:**
  - Static Letters (A–I, K–Y) + Numerals (0–9): **15 takes per character per signer** across 3 environmental variations.
  - Dynamic Letters (J, Z): **10 dynamic video takes per letter per signer**.
  - Total Target Samples: $12 \text{ signers} \times ((34 \times 15) + (2 \times 10)) = 12 \times (510 + 20) = \mathbf{6,360 \text{ samples}}$.

---

## 3. Environmental Capture Setup & Permutations

Every participant must record across three distinct environmental regimes:

```
+--------------------------------------------------------------------------------------------------+
|                                    CAPTURE REGIME SPECIFICATION                                  |
+--------------------------------------------------------------------------------------------------+
|                                                                                                  |
|   [ Regime 1: Controlled Diffuse Daylight ]                                                      |
|   - Lighting: Diffuse natural daylight from front/side window (400–600 lux).                     |
|   - Background: Neutral wall with minimal clutter.                                               |
|   - Camera Distance: 0.8 meters (typical laptop typing distance).                                |
|                                                                                                  |
|   [ Regime 2: Low-Angle Indoor Artificial Light ]                                                |
|   - Lighting: Single overhead warm LED or fluorescent lamp (150–250 lux, low exposure).          |
|   - Background: Complex domestic background (doorway, living room furniture, computer monitor).  |
|   - Camera Distance: 1.2 meters (medium-shot framing upper torso and head).                      |
|                                                                                                  |
|   [ Regime 3: Asymmetric Backlit / Side-Lit ]                                                    |
|   - Lighting: Strong lateral desk lamp or back window causing self-shadowing on fingers.        |
|   - Background: High-contrast cluttered home office setting.                                     |
|   - Camera Distance: 0.6 meters (close-up framing hands and chest).                              |
|                                                                                                  |
+--------------------------------------------------------------------------------------------------+
```

---

## 4. Optical & Sensor Specifications

* **Primary Sensor:** Standard laptop webcam ($1280 \times 720$ @ 30 FPS, uncalibrated rolling shutter).
* **Secondary Sensor:** Mobile phone front-facing camera ($1920 \times 1080$ @ 30/60 FPS).
* **Color Space:** Standard 8-bit BGR/RGB without software beauty filters or HDR smoothing.
* **Aspect Ratio:** 16:9 widescreen.
* **Exposure:** Auto-exposure enabled (to mirror realistic user conditions).

---

## 5. Capture Protocols by Sign Category

### 5.1 Static Alphabet (A–I, K–Y) & Numerals (0–9)
1. **Pose Inception:** Signer sits comfortably in front of the camera with hands resting on the desk.
2. **Transition:** Signer raises hand into the designated ISL configuration (both single-handed and double-handed variants are recorded in distinct sub-sessions).
3. **Hold Duration:** Signer holds the static handshape steadily for **1.5 seconds**.
4. **Variations per Take:** Across the 15 takes, the signer introduces minor realistic perturbations:
   - Pitch/Yaw wrist rotations of $\pm 10^{\circ}$.
   - Depth variations ($\pm 10\text{ cm}$ closer/farther from camera).
   - In double-handed signs, alternating dominant/subordinate hand positions slightly.
5. **Frame Extraction:** The central 5 frames of the hold phase are extracted to capture subtle finger micro-tremors without transition blur.

### 5.2 Dynamic Letters (J and Z)
1. **Letter 'J' Protocol:**
   - Dominant index finger raised upward in starting neutral ready position.
   - Hand executes downward stroke and fluid upward hook curving toward the chest.
   - Continuous video recorded from movement onset to rest return ($1.0$ to $2.0$ seconds duration).
2. **Letter 'Z' Protocol:**
   - Dominant index finger (or index-middle pair depending on regional dialect) initiates horizontal stroke from left to right.
   - Hand executes diagonal downward-left cut.
   - Hand executes final horizontal bottom stroke from left to right.
   - Continuous video recorded ($1.2$ to $2.5$ seconds duration).
3. **Capture Format:** H.264 MP4 container at 30 FPS, constant frame rate (CFR), audio disabled.

---

## 6. Informed Consent, Privacy & Ethical Compliance

1. **Explicit Written Consent:**
   - Every participant must sign an Informed Consent Agreement explicitly consenting to the capture of upper-body video and hand gestures for artificial intelligence research.
   - Volunteers retain the right to withdraw their data at any stage prior to model training.
2. **Data Minimization & Privacy Preservation:**
   - Raw face and body videos are stored on encrypted local SSD storage (`SignBridgeAI/datasets/raw/phase2_alphabet/inhouse_sba/`).
   - For public open-source model releases, **only anonymized numerical landmark coordinates** (MediaPipe JSON/NPY arrays) are distributed. Raw video containing recognizable participant faces will **never be published publicly** without explicit secondary consent.
3. **Deaf Community Collaboration:**
   - Capture protocols and sign correctness are vetted against ISLRTC certified interpreters to ensure linguistic validity.

---

## 7. Quality Assurance & Annotation Pipeline

Every recorded clip passes through an automated ingest verification script:
1. **FFmpeg Container Check:** Confirm 30 FPS, non-zero duration, valid H.264 stream.
2. **MediaPipe Landmark Pass Rate:** Confirm both hand landmarker and pose landmarker successfully track keypoints across $\ge 90\%$ of frames.
3. **Linguistic Sanity Review:** Video playback verified against ISLRTC manual alphabet chart.
4. **Metadata Generation:** Record `sample_id`, `signer_id`, `character`, `variant`, `lighting_regime`, `camera_id`, `handedness`, and `sha256` in `sba_real_manifest.csv`.

---

## 8. Data Split Architecture (Zero-Leakage Signer Partition)

Under no circumstances will images of the same participant be scattered across training and testing sets.

* **Training Partition (60%):** Signers S01, S02, S03, S04, S05, S06, S07.
* **Validation Partition (20%):** Signers S08, S09.
* **Held-Out Test Partition (20%):** Signers S10, S11, S12 (Zero-shot unseen signers, including 1 left-handed signer and 2 right-handed signers).
