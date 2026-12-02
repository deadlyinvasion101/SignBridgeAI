# SignBridge AI — Recording Equipment & Setup Checklist (Phase 12.12)

> **Status:** `PLANNED_FIELD_CHECKLIST` — Do not execute recordings until consent documents and prompt review are finalized.

---

## 1. Camera & Hardware Specification

- [ ] **Required Primary Camera:** USB webcam / mirrorless webcam (`1080p` preferred, minimum `720p`) mounted on a rigid tripod at **eye-to-chest height**, straight frontal (`0°` azimuth), locked **30.0 fps** (disable variable/low-light frame drop in OS camera settings).
- [ ] **Optional Secondary Camera:** Identical or `720p/1080p` `30 fps` webcam positioned at **`30°–45°` horizontal angle** (avoid `90°` extreme profile to prevent wrist/elbow self-occlusion).
- [ ] **Capture Sync Rule:** If dual cameras are active, perform a crisp **single hand-clap / visual LED flash** visible to both lenses at the start of each 10-prompt block, and record identical `synchronized_group_id` + `sentence_prompt_id` in session logs.
- [ ] **Local Encrypted Storage:** Laptop with `>= 50 GB` free encrypted space, verified power supply, and zero automatic cloud sync (disable OneDrive/Google Drive auto-upload on the capture directory).

## 2. Framing, Visibility & Signer Comfort

- [ ] **Vertical Framing:** Waist/mid-thigh up to **`15–20 cm` above top of head** so overhead signs never clip.
- [ ] **Horizontal Framing:** Full outstretched arm span (`T-pose` quick check before Take 1) fits comfortably inside frame margins (`>= 10%` side padding) for **both** primary and `30°–45°` cameras.
- [ ] **Rest-to-Rest Capture:** Start recording `~1.0 s` before hands lift from rest and stop `~1.0 s` after hands return to rest so onset/offset transitions remain intact.
- [ ] **Natural Signing Priority:** Explicitly instruct participant to sign at their **normal comfortable speed**; **never** ask the signer to slow down artificially or shrink signing space to fit an overly tight lens—widen the camera distance instead.

## 3. Lighting & Environmental Diversity

- [ ] **Consistent Key Lighting:** Soft diffuse frontal lighting (avoid harsh overhead shadows under eyebrows/chin or bright backlit windows behind signer).
- [ ] **Natural Cross-Signer Variation:** Record across **multiple realistic indoor rooms/lighting setups** and plain clothing contrasting with skin tone across different participants (reduces studio-overfitting).
- [ ] **File Naming Convention at Capture:** `<signer_id>_<prompt_id>_take<1|2>_<frontal|oblique>.mp4` logged immediately in session CSV with participant check-off.
