# SignBridge AI — Native-Signer Pilot Consent & Governance Templates (P12.14)

> **DRAFT — REQUIRES INSTITUTIONAL / ETHICS REVIEW AND APPROVAL BEFORE USE.**
>
> **Legal & Institutional Disclaimer:** These templates are working academic drafts prepared for faculty advisor and institutional ethics committee review. They are **not** legal advice, **not** legally sufficient on their own, and **not** a substitute for formal institutional / IRB approval. No participants are enrolled and zero recordings exist as of `2026-11-25`.

---

## Identity & Consent Vault Separation Rule

- All signed paper/PDF forms containing legal names, signatures, contact numbers, or email addresses **MUST be stored in a separate, access-restricted offline Identity Vault** managed by the faculty supervisor / student researcher outside the SignBridge AI code/dataset repository.
- The research repository (`datasets/`, CSV manifests, logs) may contain **only pseudonymous identifiers** (e.g., `ns_pilot_s01`) linked back to the offline Identity Vault solely for withdrawal/deletion fulfillment.

---

## Template 1: Participant Information Sheet
**DRAFT — REQUIRES INSTITUTIONAL / ETHICS REVIEW AND APPROVAL BEFORE USE.**

- **Study Title:** SignBridge AI — Continuous Indian Sign Language Pilot Corpus (Academic Research)
- **Researcher & Supervisor:** `[Student Name]`, B.Tech CSE | Supervisor: `[Faculty Advisor Name, Department, Institution]`
- **Purpose:** Evaluate accessible video recording, natural ISL linguistic transcription, and strictly face-free upper-body/hand skeletal recognition (`300-D` V2 coordinate pipeline).
- **What Participation Involves:** Signing `20–30` (workflow pilot) or up to `50` everyday prompts (`1–2` takes each, ~30–60 minutes with breaks) in your natural ISL on a frontal webcam (plus optional angled view). No audio is required.
- **Visual Privacy & Face-Free AI Inputs:** Even where video framing captures head/neck clearance, downstream AI feature arrays **extract ONLY hands, wrists, elbows, shoulders, and torso posture**. **No facial landmarks, Face Mesh, eyes, nose, eyebrows, lips, or expression features are ever extracted or fed to SignBridge AI models.**
- **Risks & Benefits:** Minimal risk (physical fatigue mitigated by frequent breaks); contributes to accessible Indian Sign Language technology research. Fair session honorarium and travel reimbursement are provided per institutional guidelines regardless of withdrawal.
- **Confidentiality & Voluntary Withdrawal:** Participation is completely voluntary. Selecting which permissions you grant below is independent and optional.

---

## Template 2: Informed Consent & Granular Permission Form
**DRAFT — REQUIRES INSTITUTIONAL / ETHICS REVIEW AND APPROVAL BEFORE USE.**

Assign offline Identity Vault mapping: `Legal Name [Stored Offline Only] <--> Pseudonymous Signer ID: ns_pilot_s___`

Please initial `[ ___ ]` independently for **each** section (`Yes / No`). **Refusing any later item does NOT invalidate participation or honorarium.**

### A. Video-Recording Permission *(Required to Record)*
- `[ YES ___ ] / [ NO ___ ]` I consent to be video-recorded while signing everyday ISL prompts under approved framing/SOP rules (`03_recording_sop_and_checklist.md`).

### B. Research-Data Use Permission *(Independent of Model Training & Public Sharing)*
- `[ YES ___ ] / [ NO ___ ]` I grant permission for my pseudonymous recordings (`ns_pilot_s___`) to be stored locally (encrypted/access-restricted) and viewed offline by authorized team researchers and qualified Deaf/interpreter annotators for ISL gloss transcription and linguistic analysis.

### C. AI Model-Training Permission *(Independent of Research Viewing)*
- `[ YES ___ ] / [ NO ___ ]` I grant permission for strictly **face-free skeletal coordinate features** (hands, arms, shoulders, torso ONLY; zero facial landmarks) extracted from my recordings to be used for **non-commercial academic SignBridge AI model training and evaluation** (`Stage A`). *(Consent to record/view does NOT grant model-training permission unless explicitly marked `YES` here.)*

### D. Optional Public-Release & External Data-Sharing Permission *(Strictly Optional — Default NO)*
- `[ YES ___ ] / [ NO ___ ]` **Option D1 (Pose Tensors Only):** Permit public academic sharing of anonymized, face-free `300-D` skeletal coordinate `.npy` tensors (excluding raw video pixels).
- `[ YES ___ ] / [ NO ___ ]` **Option D2 (De-Identified Still Frames / Academic Figures):** Permit single blurred-face illustration frames in thesis/paper figures *(never unblurred raw video public release)*.
- *(If both D1 and D2 are `NO`, recordings and derived features remain **`restricted_internal_only`**.)*

### E. Future Commercial Use
- `[ NO — Strictly Non-Commercial Academic Research Only ]` *(Any future commercial use is prohibited unless a separate ethics-approved amendment and new participant consent are executed.)*

**Participant Signature:** `____________________` | **Date:** `__________`  
**Researcher Witness Signature:** `____________________` | **Date:** `__________`  
**Faculty Advisor / Ethics Ref #:** `____________________`

---

## Template 3: Withdrawal & Data-Deletion Request Record
**DRAFT — REQUIRES INSTITUTIONAL / ETHICS REVIEW AND APPROVAL BEFORE USE.**

- **Withdrawal Request ID:** `WDR-__________` | **Date Received:** `__________`
- **Pseudonymous Signer ID:** `ns_pilot_s___` *(resolved via offline Identity Vault)*
- **Scope Requested:** `[ ] Delete raw MP4/MOV recordings` | `[ ] Delete derived .pose / .npy feature files` | `[ ] Remove all metadata rows from active manifests`
- **Exclusion / Purge Verification Checklist:**
  - `[ ]` Raw video files purged and SHA256 ledger marked `WITHDRAWN_DELETED`.
  - `[ ]` Derived `.pose` / `300-D` `.npy` arrays purged.
  - `[ ]` Manifest rows removed (`pilot_intake` confirms `0` remaining samples for `ns_pilot_s___`).
  - `[ ]` Confirmation delivered to participant without retaining PII inside repository logs.
- **Verified By (Researcher & Advisor):** `____________________` | **Completion Date:** `__________`
