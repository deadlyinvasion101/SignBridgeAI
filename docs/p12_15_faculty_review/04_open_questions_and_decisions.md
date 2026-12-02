# SignBridge AI — Documentation Consistency Audit & Open Decisions (P12.15)

> **Purpose:** Records factual cross-checks across `P12.12`, `P12.12.1`, `P12.13.1`, and `P12.14` documentation, highlights genuine inconsistencies or missing operational parameters, and lists unresolved decisions requiring faculty-supervisor resolution. No authoritative files were altered to hide these findings.

---

## 1. Cross-Document Consistency Findings

### Finding C1 — Camera Vertical Framing Guidance Differs Between P12.12 and P12.14
- **P12.12 (`datasets/metadata/p12_12/recording_equipment_setup_checklist.md`, line 16):** Recommends framing from waist/mid-thigh up to `15–20 cm` above the head so overhead signs do not clip and human annotators can read facial/non-manual context in raw video (`consent_and_privacy_drafts.md`, line 22), while extracting strictly face-free `300-D` V2 pose coordinates downstream.
- **P12.14 (`docs/p12_14_native_pilot_pack/03_recording_sop_and_checklist.md`, line 14):** Establishes **face-excluding / chin-down framing** as the primary preference when feasible, falling back to centered upper-body framing only if overhead/face-proximate signs risk clipping (still deleting face pixels/landmarks from downstream models).
- **Why Decision Is Needed (`OQ-01`):** Signs touching or near the chin/forehead (e.g., family, time, or question cues across prompts `P01`–`P49`) may lose visual place-of-articulation clarity for **human ELAN annotators** if cropped strictly below the chin, whereas retaining head framing in raw video increases raw-video identifiability (requiring tighter encrypted deletion deadlines). Note also that Consent Option `D2` (face-blurred figures) only applies if faces appear in raw captures.

### Finding C2 — Manifest Column & Enum Naming Differences Between P12.12 Spec and P12.14 Validator
- **P12.12 (`datasets/metadata/p12_12/evaluation_protocols_split_spec.json`, lines 46–68 & `annotator_qa_protocol.md`, line 40):** Lists a 21-column planned manifest schema (`original_video_ref`, `sentence_prompt_id`, `camera_viewpoint`, `synchronized_group_id`, `qa_reviewer_id`, `verification_status` expecting `verified_deaf_annotator` or `verified_dual_review`, single `signer_consent_status`).
- **P12.14 (`src/conversational/pilot_intake.py` & `datasets/metadata/p12_14/native_pilot_intake_manifest_template.csv`):** Implements a stricter 32-column manifest (`provenance_ref`, `prompt_id`, `sentence_id`, `utterance_group_id`, `camera_view`, `take_id`, `reviewer_id`, `annotation_status` accepting **`verified`** or **`verified_dual_review`**, and **4 independent permission columns**).
- **Operational Impact:** Authoritative P12.12 files remain unchanged for historical auditability. Future recording sessions **must** populate the P12.14 32-column template (`native_pilot_intake_manifest_template.csv`) and use `annotation_status = "verified"` or `"verified_dual_review"` (entering `"verified_deaf_annotator"` verbatim in `annotation_status` would be quarantined as `ANNOTATION_NOT_VERIFIED` by the existing P12.14 validator).

### Finding C3 — Legacy Consent Model (`P12.12`) Superseded by Granular Model (`P12.14`)
- **P12.12 (`consent_and_privacy_drafts.md`):** Bundled recording + research + training together with a single check for landmark-only vs blurred-face publication.
- **P12.14 (`02_consent_and_governance_templates.md` & `pilot_intake.py`):** Properly decouples Recording (`A`), Research Viewing (`B`), Model Training (`C`), and Public Release (`D1`/`D2`).
- **Operational Impact:** `02_consent_and_governance_templates.md` is the operational consent basis for IRB/supervisor review, pending IRB approval.

### Finding C4 — Authoritative Governance Register Alignment Verified (`P12.12.1` & `P12.13.1`)
- Confirmed consistent: `Native_Signer_Pilot_Planned` in `dataset_source_license_and_policy_register_v2_p12_12_1.csv` has status `PARTICIPANT_CONSENT_PENDING`, `FDMSE-ISL` has `WRITTEN_APPROVAL_REQUIRED`, `iSign_Human_Glossed_Pilot_Planned` and `ISH_NEWS_*` external assets remain blocked under `RIGHTS_CLARIFICATION_REQUIRED`, and `pilot_intake.py` binds strictly to the v2 register (`aa0fdffe31f343e50d683e22b852f86c5316368420916c28258746df18ebce5a`). No discrepancy found here.

### Finding C5 — Frame-Rate Recommendation vs Minimum Validator Floor
- **SOP (`03_recording_sop_and_checklist.md`):** Targets locked `30.0 fps` (acceptable `25–30 fps`).
- **Validator (`pilot_intake.py`):** Technical quarantine threshold is `min_fps = 20.0`, `min_width = 640`, `min_height = 480`, `duration_sec in [0.5, 30.0]`. Operators should still record at `25–30 fps` (`720p/1080p`), while `pilot_intake.py` catches severe frame-drop failures below `20 fps`.

---

## 2. Missing Operational Information Requiring Completion Before Recording

1. **Named Study Leads & Contact Details:** Exact `[Student Name]`, `[Faculty Advisor Name, Department, Institution]`, and a dedicated withdrawal contact email/channel are placeholders in `02_consent_and_governance_templates.md`.
2. **Explicit Raw-Video Retention Schedule:** Number of days/months post-QA or post-thesis viva after which encrypted raw MP4s are permanently wiped.
3. **Finalized Withdrawal Cutoff Date:** Exact calendar milestone (e.g., `14 days` prior to final thesis submission/archival) after which anonymized/aggregate thesis metrics cannot be recomputed retroactively.
4. **Participant Honorarium & Annotator Funding Source:** Exact rupee amount, payment channel (department petty cash / student self-funded / grant), and receipt handling consistent with institutional norms.
5. **Named Primary Annotator & Second Reviewer:** Verified availability and qualifications of native deaf primary annotator and certified/qualified independent reviewer.

---

## 3. Unresolved Permissions & External Blockers (From Authoritative Register)

- **`UR-06` (`Native_Signer_Pilot_Planned`):** No ethics/advisor sign-off or participant consent yet (`PARTICIPANT_CONSENT_PENDING`).
- **`UR-01` (`iSign_Human_Glossed_Pilot_Planned`):** Blocked; HTTP `200` oEmbed does not permit YouTube video download or annotation.
- **`UR-02` (`GloSL_ISL_Mirror` vs `Exploration-Lab/iSign`):** Cached poses non-commercial internal only; CC BY-NC 4.0 vs gated CC BY-NC-SA 4.0 weight distribution unresolved.
- **`UR-03` (`FDMSE-ISL`):** Blocked; RKMVERI EULA / written institutional approval not submitted/granted (`HTTP 503` portal check).
- **`UR-04` / `UR-05` (`ISH-NEWS` & `ISL-FS-Dense` videos):** Third-party broadcast / archive rights unresolved.
- **`UR-07` (`Model Weights`):** Experimental checkpoints remain strictly internal academic artifacts pending legal/attribution review.

---

## 4. Concrete Questions & Decisions for Faculty Supervisor

| Decision ID | Question Requiring Supervisor Decision | Recommended Default / Options |
| :--- | :--- | :--- |
| **`OQ-01`** | **Camera Framing Scope:** Should raw captures enforce chin-down framing wherever possible (with upper-body fallback only when overhead/chin signs clip), or capture torso + neutral head clearance strictly for offline ELAN transcription followed by post-QA raw video deletion? | **Recommended:** Confirm whether departmental ethics prefers **chin-down primary framing** (SOP P12.14) or **upper-body ELAN framing + timed raw-video purge**, testing 2–3 prompts during dry run. |
| **`OQ-02`** | **Ethics / IRB Approval Route:** Does this non-clinical student B.Tech study require full Institutional Ethics Committee (IEC/IRB) filing, or departmental supervisor + Head-of-Department ethics sign-off? | **Supervisor to confirm** exact institutional form, committee signatory, and ref # format. |
| **`OQ-03`** | **Raw Video Retention & Honorarium Policy:** What exact raw-video retention window (e.g., delete raw MP4s within `30 days` after final viva) and honorarium/travel budget should be written into Consent Form `Template 2`? | **Supervisor to specify** institutional compliance window and funding/reimbursement voucher policy. |
| **`OQ-04`** | **Annotator / Reviewer Engagement & Prompt Sign-Off:** Who can serve as native deaf primary annotator / advisor-approved ISL reviewer to vet `01_initial_pilot_prompt_schedule.csv` (`25` prompts) and QA Stage 1 clips? | **Supervisor to approve** outreach to certified local Deaf association / ISL interpreter contacts. |
| **`OQ-05`** | **Public Distribution Option (`Consent D1/D2`):** Should `Consent D1` (public release of anonymized `300-D` tensors) even be offered in Stage 1, or should Stage 1 strictly enforce `restricted_internal_only`? | **Recommended:** Keep **Stage 1 strictly `restricted_internal_only`**, limiting public figures at most to non-identifiable skeleton plots until Stage 2 ethics clearance is evaluated. |
| **`OQ-06`** | **External `FDMSE-ISL` Request:** Should the team send the drafted institutional EULA inquiry email ([fdmse_isl_access_request_email.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/fdmse_isl_access_request_email.md)) with advisor CC for future isolated pretraining comparison? | **Supervisor decision** — independent of native continuous pilot. |
