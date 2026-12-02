# SignBridge AI — Faculty Supervisor Review Package & Native ISL Pilot Plan (P12.15)

> **Document Status:** `SUPERVISOR REVIEW DRAFT — NO INSTITUTIONAL ETHICS APPROVAL OR RECORDINGS EXIST YET`
>
> **Prepared:** `2026-11-25` | **Project Type:** Final-Year B.Tech CSE Academic Research Prototype
>
> **Scope Boundary:** This package summarizes verified engineering baselines, negative/diagnostic experimental findings, dataset governance audits, and the proposed preparation plan for a consent-governed native Indian Sign Language (ISL) recording and annotation pilot. Nothing in this package claims solved continuous ISL translation, formal IRB approval, or recruited participants.

---

## 1. Project Overview and Research Objective

**SignBridge AI** is a final-year B.Tech CSE project investigating sign language recognition and translation from Indian Sign Language (ISL) to English text. Across the repository, the project consists of:
- A **production Streamlit application** supporting isolated ISL word recognition (`Phase 1`), static fingerspelling & numeral recognition (`Phase 2`), and text gloss-to-English translation (`Phase 3`).
- An **experimental continuous ISL research track** (`P12.x`) investigating whether a strictly **face-free** upper-body and hand skeletal pipeline (`300-D` V2 spatial + velocity features) can learn continuous ordered gloss sequences (`Stage A`, BiGRU-CTC) and translate glosses to natural English (`Stage B`).

**Immediate Research Objective:** Before running any further continuous model training or architectural tweaks, resolve the primary verified bottleneck—**insufficient, insufficiently diverse, clean continuous native-signer ISL training and evaluation data**—by seeking supervisor review and institutional ethics clearance for a small, ethically governed native-signer recording and annotation pilot.

---

## 2. What Is Already Implemented (Completed Engineering Work)

The following components are physically implemented and verified in the codebase (`334` automated tests passing in `SignBridgeAI/tests`, zero failures):

1. **Production Isolated & Fingerspelling Application (Preserved Unchanged):**
   - `Phase 1` Isolated Sign Classifier (`checkpoints/best.pt`): 2-layer BiLSTM + Bahdanau attention on `(64, 108)` normalized pose/hand sequences across `25` classes (`2,530,801` trainable parameters).
   - `Phase 2` Fingerspelling Classifier (`checkpoints/phase2_alphabet/best_alphabet_mlp.pt`): 3-layer residual MLP (`21,122` parameters) on `128-D` hand descriptors (`34` static classes) plus an experimental DTW trajectory prototype for dynamic `'J'` and `'Z'`.
   - `Phase 3` Gloss-to-English module and Streamlit web UI (`app/`).
2. **Repaired Experimental Continuous Stage A Pipeline (`src/conversational/`):**
   - Verified `300-D` V2 face-free feature representation (`8` upper-body landmarks `[11,12,13,14,15,16,23,24]` + `21` left hand + `21` right hand × `3` axes = `150` spatial + `150` velocity dimensions; zero facial landmarks, zero Face Mesh, zero eyes/nose/lips).
   - Padding-clean **Masked BiGRU-CTC** baseline (`checkpoints/experimental/conversational_stage_a_p12_8/stage_a_best.pt`) eliminating zero-padding projection bias, BatchNorm batch-statistics leakage, and Conv1D boundary contamination (verified batch-size 1 vs batch-size 16 max logit difference `7.63e-6`, `0` decode mismatches).
   - Audited Stage A vocabulary & gloss canonicalization rules (`src/conversational/p12_8_vocab.py`, `274` unique canonical training tokens).
3. **Dataset Governance, Provenance & Cross-Split Quarantine Engine (`P12.12.1`–`P12.13.1`):**
   - Authoritative v2 dataset governance register ([dataset_source_license_and_policy_register_v2_p12_12_1.csv](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/dataset_source_license_and_policy_register_v2_p12_12_1.csv)) independently checking license permission, written approval, third-party media rights, participant consent/ethics, methodological task suitability, and cross-dataset provenance (`src/conversational/governance.py`).
   - Superseded P12.12 CSV blocking (`SupersededRegisterError`) and cross-dataset split-conflict auditing (`19` overlapping YouTube videos / `46` segments between cached `GloSL` poses and `ISL-FS-Dense`; `7` conflicting videos / `15` segments quarantined).
4. **Offline Native-Signer Pilot Infrastructure (`P12.14`):**
   - Pilot research protocol, draft consent templates, recording SOP/checklist, and ELAN annotation specification (`docs/p12_14_native_pilot_pack/`).
   - Empty `32`-column intake manifest header ([native_pilot_intake_manifest_template.csv](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_14/native_pilot_intake_manifest_template.csv)) and offline intake validator (`src/conversational/pilot_intake.py` + `scripts/p12_14_validate_pilot_intake.py`, `10` synthetic unit tests passing).

---

## 3. What Has Been Experimentally Evaluated

| Component / Experiment | Evaluation Dataset & Protocol | Verified Quantitative Results |
| :--- | :--- | :--- |
| **Phase 1 Production BiLSTM** | INCLUDE Pilot 25 (`95` held-out test videos, `25` isolated signs) | **93.68% Top-1**, **98.95% Top-3**, Macro F1 `0.9336` |
| **Phase 2 AlphabetMLP** | ISLAN (`Signer 6` unseen test, `48` samples, `24` A–Y letters; `0` numeral test samples) | **58.33% Top-1**, **87.50% Top-3**, Macro F1 `0.4861` (drop from `85.78%` train) |
| **Phase 2 Dynamic DTW (`J`/`Z`)** | ISLAN (`Signer 6`, `2` test videos) | **50.00%** (`1/2`), extreme sample scarcity |
| **P12.8 Masked BiGRU-CTC Baseline** | `ISL-CSLTR` + `ISLVT` (`807/810` CTC-eligible; `train_all=580`, `csltr_val=96` Signer 6, `csltr_test=93` Signer 7, `islvt_val=19`, `islvt_test=19`) | CSLTR Val (Signer 6): **81.92% TER** (`1.04%` exact match); CSLTR Test (native-deaf Signer 7): **86.49% TER** (`0.0%` exact match); ISLVT Val: **100.0% TER**; ISLVT Test: **98.59% TER** |
| **P12.9 Visual-Temporal Grounding Audit** | Temporal perturbation audit on P12.8 BiGRU-CTC (`csltr_test` Signer 7) | Original: **86.49% TER** vs Shuffled frames: **83.78% TER**, Reversed frames: **85.89% TER**, Zero-velocity (`spatial_only`): **86.49% TER**, Constant mean pose: **88.29% TER** |
| **P12.10 Isolated Pretraining (`INCLUDE` 66 classes)** | Video-disjoint split across `7` student signers (`230` test clips; not signer-disjoint) | Isolated test: **78.70% Top-1**, **94.35% Top-5** (shared 54 Stage A classes: `76.09%` Top-1) |
| **P12.10 Stage A V2 Controlled Transfer** | Random-init `control_v2` vs Isolated-pretrained `treatment_v2` on `ISL-CSLTR` + `ISLVT` | `control_v2` Test (Signer 7): **84.68% TER** vs `treatment_v2` Test (Signer 7): **89.19% TER** (`val`: `81.34%` -> `76.09%`, `exact=9.38%`, `test` degraded by `+4.51 pp`; ISLVT `val=100%`, `test=98.59%`) |

---

## 4. What Existing Experiments Have and Have Not Demonstrated

**What they HAVE demonstrated:**
- Isolated sign recognition (`Phase 1`: `93.68%` Top-1 on 25 INCLUDE classes; `P12.10`: `78.70%` Top-1 on 66 INCLUDE classes) works well on clean isolated clips within small signer/camera distributions.
- Engineering defects in Stage A (`P12.6` padding leakage, BatchNorm contamination, Conv1D boundary bias, ISLVT duplicate videos) were real and have been mathematically fixed (`7.63e-6` batch invariance).
- Isolated pretraining helps optimization on training/in-domain validation data (`control_v2` val `81.34%` -> `treatment_v2` `76.09%`).

**What they have NOT demonstrated (Honest Scientific Limitations):**
- **Continuous ISL translation is NOT solved.** Held-out unseen native-deaf signer Token Error Rate remains `84.68%–89.19%` with **`0.0%` exact sentence match** on `csltr_test` (Signer 7).
- **The Stage A encoder lacks reliable visual-temporal lexical grounding on unseen continuous signers:** shuffling frames actually lowered test TER (`83.78%` vs `86.49%`), zeroing velocity left test TER unchanged (`86.49%`), and predictions collapsed heavily onto high-frequency tokens (`"I"` and `"YOU"` alone accounted for `31.2%`+`...` / top-5 tokens `64.51%` of train predictions in P12.8).
- **Transfer from isolated signs (`INCLUDE`) did NOT improve unseen native-deaf continuous recognition**, degrading Signer 7 test TER from `84.68%` to `89.19%`.

---

## 5. Dataset Sources and Unresolved Access Restrictions

Under the authoritative `P12.12.1` governance register ([dataset_source_license_and_policy_register_v2_p12_12_1.csv](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/dataset_source_license_and_policy_register_v2_p12_12_1.csv)) and [unresolved_rights_and_approval_register.csv](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/unresolved_rights_and_approval_register.csv):

| Dataset / Source | Verified Local Scope | Governing License & Current Governance Status | Usability & Blocker Summary |
| :--- | :--- | :--- | :--- |
| **ISL-CSLTR** | `660` eligible (`663` arrays across `7` signers, `97` targets) | **CC BY 4.0** (`APPROVED_FOR_STATED_RESEARCH_USE`) | Usable for Stage A research with attribution; too small (`~1.1 s` short clips, low signer diversity) |
| **ISLVT** | `147` unique clips (`1` professional signer, frontal+side pairs) | **CC BY 4.0** (`APPROVED_FOR_STATED_RESEARCH_USE`) | Single signer only; cannot evaluate unseen-signer generalization |
| **INCLUDE** | `975`/`1,203` isolated clips across `7` student signers | **CC BY 4.0** (`APPROVED_FOR_STATED_RESEARCH_USE`) | Blocked from Stage A CTC (`isolated_lexicon`); video-disjoint only (no signer IDs) |
| **GloSL-ISL Mirror (`pedroodb/glosl-isl`)** | `5,064` cached `.pose`/`.npy` clips (`234` videos; `0` glosses, `0` signer IDs) | Stated **CC BY-NC 4.0** (upstream `Exploration-Lab/iSign` is gated **CC BY-NC-SA 4.0**) | **Banned from Stage A CTC** (`0` ordered glosses/signers); NC/SA weight release review unresolved (`UR-02`) |
| **iSign Official (`Exploration-Lab/iSign`)** | `0` local files (not downloaded) | Gated **CC BY-NC-SA 4.0** (`WRITTEN_OR_GATED_APPROVAL_REQUIRED`) | Not downloaded; requires gated HF acceptance |
| **iSign Human-Glossed Pilot (`60` clips)** | `0` raw videos, `0` human glosses | Unresolved third-party YouTube/ISH News rights (`UR-01`) | **BLOCKED** — HTTP `200` oEmbed does NOT grant download or annotation rights |
| **ISL-FS-Dense** | Metadata CSVs (`46` FS segments overlapping `19` cached iSign refs) | Metadata **CC BY-NC 4.0**; raw videos not distributed (`UR-05`) | Fingerspelling CTC scope only (`38`-char vocab); `15` split-conflicting segments quarantined |
| **FDMSE-ISL (RKMVERI)** | `0` local files | Institutional EULA required (`WRITTEN_APPROVAL_REQUIRED`, `UR-03`) | **BLOCKED** — Portal HTTP `503`; draft email awaits advisor sign-off; isolated words only |
| **ISH-NEWS (Damdoo et al. 2026)** | `0` local files | Article **CC BY-NC-ND 4.0**; GDrive/Zenodo licenses & ISH broadcast copyright unverified (`UR-04`) | **BLOCKED** — No raw broadcast rights; no manual ordered ISL glosses |
| **Native Signer Pilot (`Planned`)** | `0` participants, `0` videos | Custom participant consent + institutional ethics required (`PARTICIPANT_CONSENT_PENDING`, `UR-06`) | **BLOCKED** until faculty review, ethics clearance, and signed participant consent |

---

## 6. Native-Signer Pilot Methodology (Two-Stage Plan)

Rather than attempting immediate large-scale collection or premature retraining, the pilot uses a disciplined two-stage approach ([01_pilot_research_protocol.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_14_native_pilot_pack/01_pilot_research_protocol.md)):

- **Stage 1 — Workflow & Annotation Validation Pilot (`20–30` utterances; `25` proposed prompts in `01_initial_pilot_prompt_schedule.csv`):**
  - Purpose: Validate hardware capture (`>= 25 fps`, `>= 640x480`), face-exclusion framing, SHA256 logging, offline Identity Vault separation, ELAN gloss transcription + dual-reviewer QA, and the P12.14 automated intake validator.
  - **Scientific Boundary:** `20–30` utterances **cannot** benchmark model accuracy or establish generalization.
- **Stage 2 — Expanded Native-Signer Pilot (`250–400` utterances across `4–5` adult signers, conditional on Stage 1 verification & funding/time feasibility):**
  - Target: `50` everyday prompts × `1–2` natural takes (`~2.5–8.0 s` natural cadence per utterance), prioritizing `>= 3` native deaf ISL signers (`4` native deaf + `1` CODA/certified interpreter ideal), with optional synchronized `30°–45°` secondary view.
  - Elicitation: Concept-first communication (no coaching toward English word order / "Signed Exact English").

---

## 7. Participant Recruitment Requirements

- **Eligibility:** Consenting adults (`>= 18` years old) fluent in everyday Indian Sign Language, prioritizing native deaf community signers who use ISL as their primary language.
- **Ethical Recruitment:** Community or institutional channels reviewed by the faculty supervisor; **no coercion**, no grading/academic dependency, and full **ISL-accessible briefing** (live interpreter or pre-recorded ISL video explanation) before consent.
- **Fair Compensation Policy:** Per [consent_and_privacy_drafts.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/consent_and_privacy_drafts.md), fixed per-session honorarium and travel/refreshment reimbursement independent of signing speed, prompt count completed, or later withdrawal—and separate fair linguistic pay for native deaf/certified annotators.

---

## 8. Consent and Privacy Safeguards

Per [02_consent_and_governance_templates.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_14_native_pilot_pack/02_consent_and_governance_templates.md) *(currently `DRAFT — REQUIRES INSTITUTIONAL / ETHICS REVIEW AND APPROVAL BEFORE USE`)*:
- **Offline Identity Vault Separation:** Legal names, signatures, and contact details remain strictly offline in an advisor/researcher-restricted Identity Vault; manifests and scripts hold **only pseudonymous IDs** (`ns_pilot_s01`...).
- **Independent Permission Toggles (Unbundled):**
  1. Video-recording consent (`A`).
  2. Internal research viewing & linguistic transcription (`B`).
  3. Non-commercial academic ML training on `300-D` face-free coordinates (`C`) — refusing `C` does not block participation compensation, and P12.14 validator blocks training if `C` is denied.
  4. Optional public release (`D1` anonymized pose tensors / `D2` face-blurred thesis stills; default **`restricted_internal_only`**).
  5. Strict non-commercial academic constraint (`E`).
- **Face-Free Downstream Pipeline & Visual Scope:** AI inputs extract **only** hands, fingers, wrists, elbows, shoulders, arms, and torso (`300-D` V2); facial landmarks (`468`-pt Face Mesh, eyes, nose, eyebrows, lips, expressions) are **strictly excluded everywhere downstream**.
- **Unconditional Withdrawal & Deletion:** Documented via a Withdrawal Request Record (`WDR-___`) removing raw video, derived `.npy`, and manifest rows for that `signer_id`.

---

## 9. Annotation and Quality Assurance Procedure

Per [04_annotation_specification.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_14_native_pilot_pack/04_annotation_specification.md) and [annotator_qa_protocol.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/annotator_qa_protocol.md):
- **Primary Transcription:** Qualified ISL annotator (preferably native deaf signer) watches the actual video in ELAN (never skeleton stick-figures alone) to transcribe `raw_ordered_isl_gloss` in observed ISL order plus natural `english_translation`.
- **Canonical Normalization:** Audited alias mapping (`p12_8_vocab.py`) produces `canonical_ordered_isl_gloss` while preserving `raw_ordered_isl_gloss` verbatim.
- **Anti-Fabrication Controls:** Never derive glosses from English prompts/subtitles; never fabricate uniform `(duration / N)` frame timestamps (sequence-level glosses suffice for CTC); distinguish `[UNCERTAIN:...]` (`uncertain`, quarantined for resolution), `[EMPTY]` (`verified_empty`, excluded from non-blank CTC), and missing entries.
- **Two-Tier Review:** An independent qualified second reviewer audits **`100%`** of Stage 1 utterances, and in Stage 2 **`100%`** of `val`/`test` + **`100%`** of uncertain clips + **`>= 25%`** stratified `train` clips.
- **Automated Release Gate:** Existing P12.14 validator ([p12_14_validate_pilot_intake.py](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/scripts/p12_14_validate_pilot_intake.py)) enforces schema, video integrity, SHA256 deduplication, consent toggles, provenance, and split rules before any feature extraction or training.

---

## 10. Evaluation Strategy

Per [evaluation_protocols_split_spec.json](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/evaluation_protocols_split_spec.json), downstream Stage 2 evaluation separates two non-overlapping metrics (**never averaged into one score**):
- **Protocol A (Unseen-Signer Generalization):** Signers strictly disjoint across `train` (`~60%`, e.g., `2–3` signers), `val` (`1` held-out signer), and `test` (`1` held-out native deaf signer). Requires explicit limitation disclosure if native-deaf signer diversity in `train` is limited.
- **Protocol B (Unseen-Sentence Generalization):** Prompts/sentences partitioned `70% / 15% / 15%` (`35 / 7 / 8` prompts), keeping all takes and synchronized camera angles of the same sentence in the identical split, and reporting out-of-vocabulary (`OOV`) token rate separately.
- **Multi-View / Multi-Take Lock:** Repeated takes and camera angles (`frontal`, `oblique_30`) of the same `utterance_group_id` or `(signer_id, sentence_id)` are strictly prevented from splitting across `train`/`val`/`test`.

---

## 11. Expected Limitations and Risks

- **Small Sample / Cohort Size:** Even Stage 2 (`4–5` signers, `250–400` utterances) is a modest regional academic pilot; it cannot cover all regional Indian Sign Language lexical/dialectal variation across India.
- **Stage 1 vs Benchmark Confusion Risk:** Stage 1 (`20–30` utterances) validates operational workflow and annotation quality only; reporting CTC accuracy on `25` utterances would be statistically invalid.
- **Framing vs Annotation Trade-Off:** Strict chin-down video cropping maximizes visual anonymity in raw clips, whereas certain ISL signs (`MOTHER`, `FATHER`, `TOMORROW`, `DOCTOR`) contact the chin/forehead and non-manual markers carry grammatical cues needed by human ELAN annotators.
- **Annotator Availability & Budget Risk:** Recruiting and fairly compensating qualified native deaf primary annotators and certified ISL reviewers (`DISLI`/RCI equivalent) may constrain turnaround timeline.
- **Hardware / Variable FPS Risk:** Consumer laptops/webcams can drop frame rates under low light or thermal throttling if constant frame rate and diffuse lighting are not verified pre-session.

---

## 12. Approvals and Decisions Required from Faculty Supervisor

The team requests explicit faculty-supervisor guidance and sign-off on the following decisions (detailed with option trade-offs in [04_open_questions_and_decisions.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_15_faculty_review/04_open_questions_and_decisions.md)) **before** contacting participants or recording any clip:

1. **Institutional Ethics / IRB Review Path:** Confirm whether a non-clinical academic student study requires formal institutional Ethics Committee / IRB submission vs departmental faculty-board review and written approval.
2. **Consent Form Legal & Administrative Sign-Off:** Review and approve [02_consent_and_governance_templates.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_14_native_pilot_pack/02_consent_and_governance_templates.md), specifying official supervisor contact details, raw-video retention period, withdrawal cutoff date, and honorarium/reimbursement source.
3. **Framing vs Linguistic Annotation Policy:** Decide between **Option 1** (chin-down camera framing in raw video, avoiding face capture completely where unclipped) vs **Option 2** (upper-body/head framing strictly for offline ELAN transcription + immediate face-free `300-D` V2 conversion and post-QA raw video deletion).
4. **Stage 1 Workflow Pilot Go-Ahead & Prompt Review:** Approve reviewing the `25`-prompt subset ([01_initial_pilot_prompt_schedule.csv](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_15_faculty_review/01_initial_pilot_prompt_schedule.csv)) with an invited native deaf reviewer before scheduling Stage 1 recording (`20–30` utterances across `1–2` consenting signers).
5. **External Dataset Requests (Optional Secondary Track):** Decide whether the advisor wishes to co-sign the institutional `FDMSE-ISL` EULA request email ([fdmse_isl_access_request_email.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/fdmse_isl_access_request_email.md)) and confirm whether experimental `GloSL`/`ISL-CSLTR`/`ISLVT` weights remain strictly internal to the thesis.
