# SignBridge AI — Native ISL Pilot Approval & Readiness Checklist (P12.15)

> **Status Key:** Strict factual tracking using only `NOT STARTED`, `PENDING`, or `COMPLETED`.
>
> **Verification Date:** `2026-11-25` | Zero institutional approvals or participant recordings exist at this stage.

---

## A. Faculty Supervisor Review

| Item | Requirement | Status | Evidence / Notes |
| :--- | :--- | :--- | :--- |
| A.1 | Compile and deliver Supervisor Review Package (`00_supervisor_review_package.md`) | `COMPLETED` | Created in P12.15 |
| A.2 | Faculty supervisor review of P12.8–P12.14 experimental findings & honest limitations | `PENDING` | Awaiting supervisor meeting |
| A.3 | Faculty decision on framing policy (chin-down vs ELAN-capable framing + face-free `300-D`) | `NOT STARTED` | Open question `OQ-01` in `04_open_questions_and_decisions.md` |
| A.4 | Faculty approval of initial `25`-prompt Stage 1 schedule and budget/honorarium plan | `NOT STARTED` | Schedule drafted in `01_initial_pilot_prompt_schedule.csv` |
| A.5 | Faculty decision on optional `FDMSE-ISL` access email submission (`UR-03`) | `PENDING` | Draft email ready (`fdmse_isl_access_request_email.md`) |

## B. Institutional Ethics Approval (Where Required)

| Item | Requirement | Status | Evidence / Notes |
| :--- | :--- | :--- | :--- |
| B.1 | Confirm applicable institutional IRB / Departmental Ethics Review requirement | `NOT STARTED` | Open decision `OQ-02` |
| B.2 | Finalize participant consent forms & ISL script (`DRAFT` warning removed only after IRB approval) | `PENDING` | Drafts created (`02_consent_and_governance_templates.md`); still draft |
| B.3 | Obtain formal written Institutional Ethics / Advisor clearance reference number | `NOT STARTED` | Required by `GovernanceRegistry` & P12.14 validator (`institutional_ethics_approved`) |
| B.4 | Establish physical/offline Identity Vault storage procedure approved by supervisor | `NOT STARTED` | Vault separation rule documented; physical vault not yet initialized |

## C. Participant Recruitment and Eligibility

| Item | Requirement | Status | Evidence / Notes |
| :--- | :--- | :--- | :--- |
| C.1 | Define adult (`>= 18`), voluntary, native-ISL fluency recruitment criteria | `COMPLETED` | Documented in `01_pilot_research_protocol.md` |
| C.2 | Identify community/institutional recruitment channels without coercion | `NOT STARTED` | Requires post-ethics supervisor coordination |
| C.3 | Confirm ISL-accessible pre-session explanation delivery (interpreter or ISL video) | `NOT STARTED` | Script written (`Part A`); ISL delivery person/video not assigned |
| C.4 | Recruit Stage 1 (`1–2` adult signers) / Stage 2 (`4–5` adult signers, `>= 3` native deaf) | `NOT STARTED` | Zero participants recruited |

## D. Recording and Research-Use Permissions

| Item | Requirement | Status | Evidence / Notes |
| :--- | :--- | :--- | :--- |
| D.1 | Draft unbundled Consent A (Recording) and Consent B (Internal Research Viewing/QA) clauses | `COMPLETED` | Template prepared (`02_consent_and_governance_templates.md`) |
| D.2 | Obtain signed Consent A & Consent B forms from enrolled adult participants | `NOT STARTED` | Dependent on Section B & Section C |
| D.3 | Enforce automated `recording_consent_status` & `research_use_permission` checks in validator | `COMPLETED` | Verified in `pilot_intake.py` & `test_p12_14_pilot_intake.py` |

## E. Separate Model-Training Permission

| Item | Requirement | Status | Evidence / Notes |
| :--- | :--- | :--- | :--- |
| E.1 | Draft independent Consent C (Non-Commercial Academic `300-D` ML Training) clause | `COMPLETED` | Template prepared (`02_consent_and_governance_templates.md`) |
| E.2 | Obtain signed Consent C from participants intending to permit model training | `NOT STARTED` | Dependent on ethics approval & recruitment |
| E.3 | Confirm validator quarantines samples when Consent C is denied even if A & B are granted | `COMPLETED` | Tested via `test_independent_training_permission_refusal` |

## F. Optional Public Distribution Permission

| Item | Requirement | Status | Evidence / Notes |
| :--- | :--- | :--- | :--- |
| F.1 | Draft optional Consent D (`D1` pose tensors only / `D2` face-blurred thesis stills; default NO) | `COMPLETED` | Template prepared (`02_consent_and_governance_templates.md`) |
| F.2 | Enforce default `restricted_internal_only` classification unless explicitly granted | `COMPLETED` | Verified in `pilot_intake.py` (`ELIGIBLE_INTERNAL` vs `ELIGIBLE_PUBLIC`) |
| F.3 | Institutional legal check on future public release of derived tensors or thesis figures | `NOT STARTED` | Pending supervisor & institutional policy review |

## G. Recording Equipment and Storage Readiness

| Item | Requirement | Status | Evidence / Notes |
| :--- | :--- | :--- | :--- |
| G.1 | Draft hardware, `>= 25 fps` / `>= 640x480`, lighting, and cloud-disable SOP checklist | `COMPLETED` | Documented in `03_recording_sop_and_checklist.md` & `02_recording_session_run_sheet.md` |
| G.2 | Procure/verify physical primary (`0°`) and optional oblique (`30°–45°`) webcams + tripods | `NOT STARTED` | Hardware bench-test not yet performed |
| G.3 | Provision encrypted offline capture drive (`>= 50 GB` free) with cloud sync disabled | `NOT STARTED` | Physical laptop folder & backup drive setup pending |
| G.4 | Execute dry-run technical clip validation through `p12_14_validate_pilot_intake.py` | `NOT STARTED` | Dry run with real hardware pending pre-session check |

## H. Annotator and Reviewer Availability

| Item | Requirement | Status | Evidence / Notes |
| :--- | :--- | :--- | :--- |
| H.1 | Specify ELAN / tabular glossing schema, anti-fabrication rules & `100%` Stage 1 QA | `COMPLETED` | Documented in `04_annotation_specification.md` & `annotator_qa_protocol.md` |
| H.2 | Confirm native deaf primary annotator availability & fair compensation plan | `NOT STARTED` | Open operational item `OQ-04` |
| H.3 | Confirm independent second certified/qualified ISL reviewer (`reviewer_id`) | `NOT STARTED` | Open operational item `OQ-04` |
| H.4 | Native-signer linguistic review of initial `25` draft prompts (`01_initial_pilot_prompt_schedule.csv`) | `NOT STARTED` | Currently marked `DRAFT_FOR_NATIVE_SIGNER_REVIEW` |

## I. Dataset Split and Evaluation Readiness

| Item | Requirement | Status | Evidence / Notes |
| :--- | :--- | :--- | :--- |
| I.1 | Define Protocol A (unseen-signer) & Protocol B (unseen-sentence) non-averaging rules | `COMPLETED` | `evaluation_protocols_split_spec.json` & `01_pilot_research_protocol.md` |
| I.2 | Implement automated cross-signer, cross-sentence, cross-view, & cross-take leakage gates | `COMPLETED` | Tested in `test_p12_14_pilot_intake.py` (`334` repo tests passing) |
| I.3 | Lock final `native_signer` Stage 2 split manifests after collection & dual-review QA | `NOT STARTED` | Cannot begin until Stage 1 & Stage 2 data collection complete |
