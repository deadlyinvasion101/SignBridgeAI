# SignBridge AI — Native-Signer Recording Standard Operating Procedure (SOP) & Checklist (P12.14)

> **Status:** `OPERATIONAL SOP DRAFT` — Zero recordings collected in P12.14. Respects strict face-free downstream modeling scope.

---

## 1. Strict Visual Feature Scope (Mandatory Compliance)

All recording framing and downstream landmark extraction enforce the verified SignBridge AI continuous boundary (`SignBridgeAI_Conversational_300D_V2_Hybrid`):
- **ALLOWED (Visual Signing Region):** Both **hands and fingers** (`21` left + `21` right hand landmarks), **wrists, elbows, shoulders, arms, upper-body posture, and hip/torso orientation** (`8` upper-body pose landmarks `[11,12,13,14,15,16,23,24]`).
- **FORBIDDEN (Excluded Everywhere Downstream):** **Facial landmarks, Face Mesh (`468` points), eyes, nose (`0`), eyebrows, lips, facial-expression features, or any facial-feature-based model.**

### Preferred Camera Framing Policy
- **Primary Preference (Face-Excluding / Chin-Down Framing When Feasible):** Position camera angle/crop from **just below the chin down to mid-thigh/hips**, wide enough horizontally to capture **full outstretched wingspan** of both hands/arms without finger clipping. Verify carefully whether high forehead/chin-level signs in specific prompts risk clipping; if slight upper clearance is unavoidable for specific overhead lexical signs, keep camera centered cleanly on torso/arms and strictly discard all head/face pixels and landmarks immediately upon pose extraction (**zero Face Mesh extraction permitted**).

---

## 2. Camera, Environment & Multi-View Setup

1. **Primary Camera (Required):** Stable `720p` or `1080p` webcam on tripod, fixed `>= 25 fps` (prefer locked `30.0 fps`), portrait/upper-body landscape frame covering full wingspan + shoulder-to-hip torso.
2. **Optional Secondary Camera:** Synchronized `30°–45°` oblique webcam (`720p/1080p @ 30 fps`). Perform a crisp visual sync cue (single clap / LED flash) visible to both cameras at batch start.
3. **Multi-View & Multi-Take Split Lock Rule:** Every camera view (`frontal`, `oblique_30`) and repeated take (`take1`, `take2`) of the **same underlying utterance (`sentence_id` / `utterance_group_id`) MUST remain in the exact same dataset split** (`train`, `val`, or `test`).
4. **Lighting & Background:** Soft diffuse key light (no harsh backlighting or dark shadows across fingers); matte background contrasting clearly with the signer's hands and sleeves (avoid long loose cuffs covering wrists or clothing matching skin tone).
5. **Natural Signing Speed:** Do **not** alter natural signing rhythm or reduce signing space to suit a tight crop—move the tripod back instead.

---

## 3. Sample Naming & Intake Logging Rules

- **File Naming:** `<signer_id>_<prompt_id>_take<N>_<camera_view>.mp4` (e.g., `ns_pilot_s01_P01_take1_frontal.mp4`).
- Compute SHA256 immediately after transfer to the encrypted local drive; record row in the intake manifest using **only pseudonymous `signer_id`**.

---

## 4. Printable Student Recording Checklist

- [ ] **1. Ethics & Consent Verified:** Signed offline consent forms + independent Recording, Research, Model-Training, and Public-Release choices logged (`Identity Vault` only; no PII on laptop dataset folder).
- [ ] **2. Sync & Cloud Off:** Capture directory is encrypted/offline with automatic cloud sync (OneDrive/Google Drive) disabled.
- [ ] **3. Frame & Scope Check:** Ask signer to raise arms wide (`T-pose`) and sign one practice greeting; confirm fingers, wrists, elbows, shoulders, and torso remain inside frame with `>= 10%` side padding, preferring chin-down framing where lexical signs stay unclipped.
- [ ] **4. Exposure & FPS Lock:** Confirm `25–30 fps` constant frame rate and sharp hand visibility (no motion-blur ghosting).
- [ ] **5. Natural Prompt Delivery:** Present semantic concept / prompt card; confirm rest -> sign -> rest (`~1 s` buffer before/after).
- [ ] **6. Multi-View Grouping Logged:** Confirm shared `utterance_group_id` and `sentence_id` match across `frontal` and `oblique_30` files.
- [ ] **7. Integrity Checksum:** Generate SHA256 immediately after session and run `scripts/p12_14_validate_pilot_intake.py`.
