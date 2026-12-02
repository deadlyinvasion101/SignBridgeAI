# SignBridge AI — Native ISL Pilot Recording Session Run Sheet (P12.15)

> **Operational Status:** `PRE-SESSION FIELD RUN SHEET — DO NOT RECORD UNTIL SUPERVISOR / ETHICS APPROVAL AND SIGNED CONSENT ARE OBTAINED`
>
> **Companion Documents:** Follow [03_recording_sop_and_checklist.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_14_native_pilot_pack/03_recording_sop_and_checklist.md), [02_consent_and_governance_templates.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_14_native_pilot_pack/02_consent_and_governance_templates.md), and [01_initial_pilot_prompt_schedule.csv](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_15_faculty_review/01_initial_pilot_prompt_schedule.csv).
>
> **Strict Privacy Invariant:** **NO** participant legal names, contact numbers, email addresses, or signatures may ever be entered into the research dataset, video filenames, CSV manifests, or Git/project folders.

---

## Stage 1 — Pre-Session Equipment & Environment Setup (30 Minutes Before Arrival)

- [ ] **1. Approval Gate Verified:** Confirm written faculty-advisor / ethics sign-off ref # is on file before unpacking cameras.
- [ ] **2. Capture Laptop & Cloud Isolation:**
  - Confirm `>= 50 GB` free space inside a local encrypted / password-protected project capture folder outside `SignBridgeAI/`.
  - **Disable automatic cloud backup/sync** (OneDrive, Google Drive, Dropbox) on the capture directory.
  - Plug laptop into reliable AC power (disable battery-saver USB throttling).
- [ ] **3. Camera & Frame-Rate Configuration:**
  - Mount primary webcam (`1080p` preferred, minimum `720p >= 640x480`) on rigid tripod (`0°` frontal).
  - If running optional secondary view, mount `30°–45°` oblique webcam (never `90°` side profile) on second tripod.
  - Lock camera settings to constant **`30.0 fps`** (minimum acceptable `>= 25.0 fps`; disable low-light auto-exposure frame drops).
- [ ] **4. Lighting & Background Check:**
  - Arrange soft diffuse key light from behind camera toward signer; close blinds or remove bright windows behind signer.
  - Verify plain matte background contrasting clearly with skin tone and sleeves.
- [ ] **5. Run-Sheet & Materials Ready:**
  - Print or load blank approved Participant Information Sheet + Consent Form (`Identity Vault` binder), offline Identity Vault index sheet, and the `25`-prompt cue cards ([01_initial_pilot_prompt_schedule.csv](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_15_faculty_review/01_initial_pilot_prompt_schedule.csv)).
  - Copy empty header from [native_pilot_intake_manifest_template.csv](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_14/native_pilot_intake_manifest_template.csv) into the local encrypted capture workspace (never commit real session data into `datasets/` until vetted).

---

## Stage 2 — Participant Briefing, Accessible Explanation & Consent (15–20 Minutes)

- [ ] **6. Welcome & Comfort Check:** Seat participant comfortably; confirm water, lighting comfort, and rest space are ready. Ask participant whether sleeves/watches obstruct wrists and offer clear visual contrast if comfortable.
- [ ] **7. Accessible Study Explanation in ISL:**
  - Deliver full study briefing via ISL interpreter or pre-recorded native ISL explanation video + written sheet (`Part A` of consent template).
  - Explain clearly: recording format (`MP4`, no audio needed), **face-free downstream `300-D` V2 AI features** (hands, arms, shoulders, torso only — zero Face Mesh, eyes, nose, eyebrows, or lips), how long raw videos are kept locally, and unconditional right to skip prompts, pause, or request complete deletion.
- [ ] **8. Confirm Four Independent Permissions:**
  - Guide participant to initial **`YES / NO` independently** for each section:
    - **A. Recording Permission** *(required to record)*
    - **B. Research-Data Viewing & Annotation Permission** *(independent of training/sharing)*
    - **C. Non-Commercial Academic Model-Training Permission** *(independent; refusing C does NOT bar participation honorarium)*
    - **D. Optional Public-Release Permission** (`D1` pose tensors / `D2` blurred-face figures; default `NO` -> `restricted_internal_only`)
    - **E. Non-Commercial Commitment confirmed (`NO` commercial rights)**
- [ ] **9. Assign Pseudonym & Lock Identity Vault:**
  - Assign next unused pseudonym (`ns_pilot_s01`, `ns_pilot_s02`, ...) matching `^(?:ns_pilot|signer)_[a-z0-9_]{2,24}$`.
  - Record mapping `Legal Name <-> ns_pilot_s___` strictly inside the **offline Identity Vault** and lock/secure signed paper forms away from capture laptop files.

---

## Stage 3 — Framing Calibration & Recording Environment Verification

- [ ] **10. Camera Framing & Face-Exclusion Check:**
  - Ask participant to perform a brief `T-pose` (outstretched arms + open fingers) and one practice greeting (`P01`).
  - Confirm `>= 10%` horizontal margin on all sides so extended fingertips never clip on frontal or oblique cameras.
  - Apply the supervisor-approved vertical framing rule (`04_open_questions_and_decisions.md`):
    - *If chin-down framing is selected:* position camera frame from **just below the chin to mid-thigh/hips**, confirming high chin/shoulder signs remain inside frame without clipping.
    - *If upper-body framing for ELAN transcription is approved:* frame torso + signing space cleanly, and confirm zero Face Mesh extraction occurs downstream.
- [ ] **11. Run Test Clip Verification:** Record a `3 s` framing test clip (`NOT` logged as dataset utterance), verify crisp fingers, stable `>= 25 fps`, `>= 640x480`, and delete test clip if unused.

---

## Stage 4 — Prompt Presentation, Recording & Retakes (30–45 Minutes)

- [ ] **12. Pseudonymous File Naming & Grouping Convention:**
  - Name each clip `<signer_id>_<prompt_id>_take<N>_<camera_view>.mp4` (e.g., `ns_pilot_s01_P01_take1_frontal.mp4`).
  - Assign shared `utterance_group_id` (e.g., `UG_s01_P01_t1`) and `sentence_id` (e.g., `SENT_P01`) across synchronized frontal + oblique camera files so both stay locked in the same split.
- [ ] **13. Prompt Presentation Protocol (Concept-First, Zero English-Order Coaching):**
  - Present prompt scenario/meaning visually/conceptually (`P01`–`P49` from `01_initial_pilot_prompt_schedule.csv`). Allow participant to rehearse once silently if desired.
  - Never ask participant to sign in English grammar order or slow down unnaturally.
- [ ] **14. Recording & Retake Procedure:**
  - If dual cameras are active, capture one visual sync cue (single hand clap / LED flash) at start of each 5-prompt block.
  - For each take: wait `~1.0 s` hands at rest -> signal start -> signer performs natural ISL sentence -> hold `~1.0 s` hands at rest -> stop recording.
  - Capture `1` mandatory clean take (`take1`) and optional `1` natural alternate (`take2` if helpful). Only re-record (`take2`) on signer request, accidental hand clipping, or camera glitch — never reject a take for regional ISL variation.
  - Check immediately if participant wants to skip any prompt; log `skipped` on session log without pressure.
- [ ] **15. Mandatory Breaks & Comfort Checks:**
  - Offer water and stretch break every **`5–7` prompts** (or every `10–15 minutes`), and immediately whenever requested.

---

## Stage 5 — Post-Recording Checksums, Storage & Honorarium Sign-Off

- [ ] **16. Compute SHA256 Checksums Immediately:**
  - Compute exact SHA256 for every recorded `.mp4` right after the session:
    ```powershell
    Get-FileHash -Algorithm SHA256 path\to\encrypted_videos\*.mp4 | Format-Table -AutoSize
    ```
  - Populate technical manifest columns (`sample_id`, `dataset_source=Native_Signer_Pilot_Planned`, `provenance_ref`, `signer_id`, `native_signer_status`, `prompt_id`, `sentence_id`, `utterance_group_id`, `camera_view`, `take_id`, `video_path`, `sha256`, `width`, `height`, `fps`, `frame_count`, `duration_sec`, plus verified permission flags `A/B/C/D`, `institutional_ethics_approved`, `face_free_verified=verified`).
  - Double-check **zero** PII (`names`, `emails`, `phones`, raw signatures) exists anywhere in the CSV.
- [ ] **17. Honorarium & Session Closure:** Provide agreed honorarium/reimbursement receipt (kept in offline financial/Identity Vault records) and verify participant has withdrawal contact card (`WDR` procedure).
- [ ] **18. Secure Local Storage:** Verify encrypted backup copy on offline supervisor/project drive and lock primary capture directory.

---

## Stage 6 — Annotation Handoff & Post-Session P12.14 Validation

- [ ] **19. ELAN / Dual-Review Annotation Handoff:**
  - Deliver encrypted read-only video access to qualified **Primary Annotator** (prefer native deaf ISL annotator) + **Independent Reviewer** per [04_annotation_specification.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_14_native_pilot_pack/04_annotation_specification.md).
  - Transcribe observed `raw_ordered_isl_gloss`, map `canonical_ordered_isl_gloss`, record `english_translation`, preserve `[UNCERTAIN:...]` explicitly, never invent frame timestamps, and run `100%` Stage 1 dual review (`reviewer_id`, `annotation_status="verified_dual_review"`).
- [ ] **20. Run P12.14 Offline Intake Validator:**
  ```powershell
  SignBridgeAI\.venv\Scripts\python.exe SignBridgeAI/scripts/p12_14_validate_pilot_intake.py `
    --manifest path\to\encrypted_session\pilot_manifest.csv `
    --video-root path\to\encrypted_videos `
    --protocol both `
    --out-json SignBridgeAI\logs\p12_15_session_intake_report.json `
    --out-md SignBridgeAI\logs\p12_15_session_intake_summary.md
  ```
- [ ] **21. Review & Quarantine Triage:** Inspect every quarantined sample (`[UNCERTAIN:...]`, missing QA, denied `model_training_permission`, checksum error, or split leakage) before authorizing any `300-D` V2 face-free feature extraction.
