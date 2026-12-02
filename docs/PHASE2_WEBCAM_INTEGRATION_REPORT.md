# SignBridge AI — Phase 2 Webcam Integration Report
## Dual-Engine Live Translate Architecture, WebRTC Frame Processor, and Character Accumulator

**Date:** 2026-11-23  
**Role:** Senior Streamlit Application Engineer & Computer Vision Systems Architect  
**Project:** SignBridge AI  
**Milestone:** Phase 2, Step 4 — Guarded Alphabet Inference Engine & Webcam Integration  
**Modified View:** `SignBridgeAI/app/views/live_translate.py`  

---

## 1. Executive Summary

We have upgraded SignBridge AI's Live Translate studio from a single-model viewer into a **dual-engine human-centric translation workspace**:
- **Engine 1: Isolated Word Signs (Phase 1):** Real-time recognition of 25 full-body ISL signs using the 2.53M-parameter BiLSTM with temporal debouncing, sentence building, and gloss sequence expansion.
- **Engine 2: Alphabet & Numeral Fingerspelling (Phase 2 Experimental):** Real-time manual alphabet and numeral recognition using the 21.1K-parameter `AlphabetMLP` with 5-frame consensus voting and an interactive character accumulator.

Both engines coexist cleanly within the unified Midnight Signal UI shell, preserving 100% of Phase 1 functionality while introducing fingerspelling capabilities.

---

## 2. Dual-Engine Architecture & Mode Switching

A segmented control at the top of the Live Translate workspace lets the user toggle between recognition modes:

```
                               Live Translate Studio
                                        │
           ┌────────────────────────────┴────────────────────────────┐
           ▼                                                         ▼
Mode 1: Word Signs (Phase 1)                              Mode 2: Alphabet & Numerals (Phase 2)
- BiLSTM Holistic Model (25 classes)                      - AlphabetMLP (34 classes)
- MediaPipe Holistic (108-D)                              - MediaPipe HandLandmarker (126-D)
- Window: 40 frames, SeqLen: 64                           - 5-Frame Consensus Voter (4/5)
- Sentence Builder & Gloss Sequence                       - Character Accumulator & Editing Actions
- Vocabulary: 25 Isolated Signs                           - Vocabulary: 24 Letters + Numbers 1-10
```

### Seamless Mode Transitioning Without Camera Disconnect:
- The WebRTC background worker processor (`LiveTranslateVideoProcessor`) accepts a thread-safe shared configuration dictionary (`shared_config = {"mode": "word_signs" | "alphabet"}`).
- When the user selects a different mode in the UI, Streamlit updates `shared_config["mode"]`.
- The background video loop inspects `shared_config["mode"]` on every frame, switching feature extractors, neural networks, and HUD drawing overlays instantly **without disconnecting the video stream or forcing the user to click 'START' again**.

---

## 3. WebRTC Video Frame Processor Implementation

```python
class LiveTranslateVideoProcessor:
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        active_mode = self.shared_config.get("mode", "word_signs")

        if active_mode == "alphabet":
            # 1. Extract 126-D hand landmarks + 2-D mask
            feat, mask, meta = self.alphabet_extractor.extract_from_image(img)
            # 2. Process frame through defensive accumulator
            snap = self.alphabet_accumulator.process_frame(feat, mask)
            # 3. Update thread-safe UI state container
            self.alphabet_state.update(snap)
            # 4. Draw Midnight Signal Alphabet HUD
            img = self._draw_alphabet_hud(img, snap, meta, self.fps)
        else:
            # Phase 1 Holistic pipeline (100% preserved)
            ...
        return av.VideoFrame.from_ndarray(img, format="bgr24")
```

### Thread Safety Guarantee:
Streamlit's main execution thread and the WebRTC worker thread are completely decoupled:
- `st.session_state` is **never evaluated inside the worker thread**.
- Communication occurs via thread-safe mutex containers: `ThreadSafeSignState` (for Word Signs) and `ThreadSafeAlphabetState` (for Alphabet Mode).

---

## 4. UI/UX Workspace Layout (Midnight Signal Aesthetic)

The interface follows the asymmetric 65/35 focal split established in our UI quality guidelines:

### Left Column (65% Width): Video & Framing Panel
- **Framed Container:** Rounded `#26334C` borders with dark background `#0B111E`.
- **Status Header Bar:** Pulsing status dot, active mode badge (`LIVE CAMERA • ALPHABET & NUMERALS`), and signer stream indicator.
- **WebRTC Camera Stream:** Real-time 30 FPS video feed with live computer vision HUD.
- **HUD Overlays:**
  - Status pill: `ALPHABET MODE | FPS: 30.0`
  - Recognition badge: `NO HANDS DETECTED` (red), `STABILIZING (4/5)` (yellow), `STABLE: A` (green), or `SUSTAINED: A (RELEASE TO RE-ARM)` (cyan).
  - Bottom-left overlay card displaying active candidate and model score.
- **Footer Bar:** Connection telemetry (`Connected (30 FPS • MediaPipe HandLandmarker)`) and hardware label.
- **Framing & Lighting Guidelines Expander:** Actionable recommendations on positioning, lighting, and pacing.

### Right Column (35% Width): AI Telemetry & Typing Workspace
1. **Consensus Steps Indicator:**
   Visual pipeline stepper: `1. Hand Detected → 2. Consensus (4/5) → 3. Stable Candidate → 4. Committed`.
2. **Current Recognition Card:**
   - Real-time recognition state badge.
   - Large candidate character display (`32px`, bold).
   - Uncalibrated model score progress bar with honest label: `HEURISTIC MODEL SCORE (UNCALIBRATED): 84.2%`.
3. **Interactive Top-3 Candidate Chips:**
   Three clickable buttons (`[ 1. A (84%) ]  [ 2. T (11%) ]  [ 3. S (3%) ]`) allowing one-click selection of alternative letters.
4. **Fingerspelling Action Buttons:**
   - ✍️ **Add Character:** Commits current stable candidate into text buffer.
   - ⎵ **Space:** Adds word separation.
   - ⌫ **Back:** Deletes previous character.
   - 🗑️ **Clear:** Resets text buffer.
5. **Constructed Text Buffer Card:**
   Monospace terminal container with character and word counters displaying the live string.
6. **Experimental Dynamic J & Z Panel:**
   Expander explaining that J and Z require trajectory motion and providing manual confirmation triggers.
7. **Coverage & Limitations Reference:**
   Clear notice confirming 24 static letters, numbers 1–10, unsupported digit 0, and experimental dynamic J/Z.

---

## 5. Full-Width Bottom Section: Session Activity Timeline

Below the two-column workspace, a full-width timeline records every confirmed event:
- In **Word Signs Mode:** Displays historical sign sequence, timestamp, confidence, and English gloss translation.
- In **Alphabet Mode:** Displays fingerspelled keystroke log (timestamp, confirmed character, model score, confirmation source, and resulting text buffer).
- One-click clear buttons allow resetting session logs cleanly.
