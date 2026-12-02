# SignBridge AI — Native ISL Signer Pilot Research Protocol (P12.14)

> **Status:** `DRAFT PROTOCOL — INSTITUTIONAL / ETHICS REVIEW & SIGNER APPROVAL PENDING`
>
> **Workspace Verification (2026-11-25):** No ethics approval has been obtained, no participants have been recruited, and zero native-signer recordings exist in the workspace. Nothing in this protocol claims prior IRB/ethics sign-off or collected participant data.

---

## 1. Research Objective & Staged Scope

**Objective:** Establish an ethically governed, linguistically faithful, face-free continuous Indian Sign Language (ISL) dataset infrastructure to address unseen native-signer generalization gaps identified in experimental Stage A baselines (`ISL-CSLTR`: `663` sequences, `ISLVT`: `147` sequences across `1` signer).

- **Stage 1 — Workflow & Annotation Validation Pilot (`20–30` utterances):**
  - Strictly evaluates end-to-end camera framing, SHA256 file intake, pseudonym assignment, ELAN gloss transcription, dual-reviewer QA, and the offline intake validator ([pilot_intake.py](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/src/conversational/pilot_intake.py)).
  - **Explicit Scientific Boundary:** A `20–30` utterance workflow pilot is **not** statistically sufficient to establish model accuracy, WER/TER convergence, or unseen-signer generalization.
- **Stage 2 — Expanded Native-Signer Pilot (`250–400` utterances across `4–5` adult signers, contingent on ethics approval & feasibility):**
  - Preferably includes **`>= 3` native deaf ISL signers** (ideally `4` native deaf signers + `1` CODA or certified ISL interpreter, `50` prompts × `1–2` takes).
  - Supports initial unseen-signer and unseen-sentence Stage A CTC benchmarking under strictly separated manifests.

---

## 2. Participant Eligibility & Recruitment Considerations

- **Inclusion Criteria:** Consenting adults (`>= 18` years old) fluent in everyday Indian Sign Language (prioritizing native deaf signers using ISL as a primary daily language).
- **Voluntary Community Engagement:** Recruitment only through appropriate faculty-reviewed community/institutional channels, ensuring full ISL-accessible explanations prior to scheduling.
- **No Coercion / Independent Decision:** Participation eligibility does not obligate consent for public distribution or commercial deployment (see independent permission controls in `02_consent_and_governance_templates.md`).

---

## 3. Recording Procedure

1. Complete pre-session briefing using the **ISL-accessible study explanation** and obtain independent written consent selections prior to activating any camera.
2. Verify hardware framing and **face-free visual scope** rules per [03_recording_sop_and_checklist.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_14_native_pilot_pack/03_recording_sop_and_checklist.md): capture full hand/finger articulation, arms, shoulders, elbows, wrists, and torso without capturing or retaining facial features in downstream model inputs.
3. Capture `1–2` natural-speed takes per prompt, leaving `~1 s` rest buffer before onset and after offset.
4. Immediately compute file SHA256 checksums and log metadata using pseudonymous `signer_id` codes.

---

## 4. Prompt Administration

- Use curated everyday prompts derived from [candidate_conversational_prompts_50.csv](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/candidate_conversational_prompts_50.csv) (greetings, people/pronouns, daily routines, food/family, travel, campus life, healthcare, Q&A, scheduling, requests).
- **Natural ISL Elicitation:** Communicate semantic intent rather than reading English syntax word-for-word. Never coach signers to match English grammar or word order.
- Select `20–30` prompts for Stage 1 workflow validation across `1–2` consenting signers before scaling to the `50`-prompt Stage 2 plan.

---

## 5. Video Storage & Pseudonymous Identification

- **Physical Identity Vault Separation:** Signed consent documents, contact records, and legal names reside strictly offline/separate from the research repository and dataset manifests (never committed to Git or placed in `datasets/`).
- **Pseudonymous Manifest Identifiers:** Dataset manifests use strictly pseudonymous IDs (e.g., `ns_pilot_s01`, `ns_pilot_s02`) and contain **zero** participant names, emails, or phone numbers.
- **Raw Video Security:** Raw MP4/MOV recordings remain encrypted locally solely for authorized linguistic transcription/QA unless explicit separate consent authorizes blurred figures or restricted release. Downstream `300-D` V2 pose tensors drop all `468` facial landmarks and nose landmarks.

---

## 6. Gloss Annotation & English Translation Workflow

Follow [04_annotation_specification.md](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/p12_14_native_pilot_pack/04_annotation_specification.md):
- **Primary Transcriber:** Qualified ISL annotator (preferably native deaf signer) transcribes `raw_ordered_isl_gloss` in actual signed temporal order plus a natural `english_translation`.
- **Canonicalization:** Apply audited aliases (`p12_8_vocab.py` / `p12_12/annotation_guideline_and_canonical_dict.json`) into `canonical_ordered_isl_gloss` while preserving raw transcription untouched.
- **No Fabrication:** Never derive glosses from English prompts/subtitles; never invent frame-level timestamps.

---

## 7. Quality Assurance & Reviewer Responsibilities

- **Reviewer Verification:** An independent second qualified ISL annotator (`reviewer_id`) reviews `100%` of Stage 1 (`20–30` utterances) and `100%` of `val`/`test` + `>= 25%` stratified `train` clips in Stage 2.
- **Uncertainty Handling:** Unresolved ambiguity (`[UNCERTAIN:...]`, `annotation_status = "uncertain"`) must be preserved explicitly and automatically quarantined by the offline validator (`pilot_intake.py`) rather than guessed.
- **Intake Gate:** No clip enters a released training manifest unless the offline validator verifies metadata, video integrity, SHA256, consent/permissions, provenance, and split rules.

---

## 8. Data Access, Retention, Withdrawal & Privacy Considerations

- **Granular Permission Separation:** Recording consent, internal academic research use, AI model training, and public distribution are tracked as **four independent boolean/status permissions** per participant/sample.
- **Withdrawal Procedure:** Any participant may submit a signed/logged withdrawal & deletion request at any point before archival; the corresponding `signer_id` rows must be immediately removed from raw storage, derived features, and manifests (logged via withdrawal receipt without retaining PII in code).
- **Retention:** Institutional/advisor-approved retention window governs raw video deletion after `300-D` V2 extraction and QA verification.

---

## 9. Evaluation Methodology & Known Limitations

Following [evaluation_protocols_split_spec.json](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/evaluation_protocols_split_spec.json):
- **Protocol A (Unseen-Signer):** `train`, `val`, and `test` signers strictly disjoint (zero views/takes of `val`/`test` signers in `train`). Measures cross-signer visual-temporal generalization. Requires `>= 3` signers (preferably `4–5` with `>= 3` native deaf signers; explicit limitation disclosure required if training native-signer diversity is small).
- **Protocol B (Unseen-Sentence):** `sentence_id`s strictly disjoint across `train`, `val`, and `test`; all repeated takes and synchronized camera views of one utterance stay in the same partition. Measures compositional sentence recombination.
- **Mandatory Limitation Notice:** The two protocol metrics must never be averaged into one score, and the initial `20–30` utterance workflow pilot must never be reported as a model generalization benchmark.
