# SignBridge AI — Phase 12.12 Annotator Quality Assurance (QA) Protocol

> **Status:** `PLANNED_QA_PROTOCOL` — Ready for annotation onboarding; zero Stage A training runs may ingest new data until all QA gates pass.

---

## 1. Two-Tier Qualified Annotator Workflow

1. **Primary Transcription (`Annotator A`):**
   - Must be a **fluent native deaf ISL user** (or deaf-community primary ISL annotator).
   - Views frontal (and optional `30°–45°` oblique) video directly in ELAN / synchronized video player — **never** skeleton/pose stick-figures alone.
   - Populates `raw_ordered_isl_gloss`, `english_translation`, `signer_id`, and uncertainty flags (`[UNCERTAIN:...]`).
2. **Independent Verification & Disagreement Audit (`Annotator B`):**
   - Must be a second qualified ISL annotator or certified ISL interpreter (`DISLI`/RCI equivalent or senior native deaf reviewer).
   - Reviews **100%** of `val` and `test` clips, **100%** of clips marked uncertain by Annotator A, and at least a **25% stratified sample** of `train` clips per signer.
   - Reviews gloss order, missing signs, compound sign splits vs merges (`GRANDMOTHER` vs `GRAND MOTHER`), and fingerspelling spans (`FS:...`).

---

## 2. Disagreement Resolution & Uncertainty Preservation

- **Token Order / Lexical Conflict:** Annotators A & B jointly inspect the clip at `0.5×` speed. If consensus is reached, `canonical_ordered_isl_gloss` is updated while **`raw_ordered_isl_gloss` remains preserved verbatim**.
- **Unresolved Regional or Sign Ambiguity:** Do **not** guess or force agreement by defaulting to the English prompt. Set `verification_status = "uncertain_disputed"` and exclude from CTC training splits until resolved or formally archived as out-of-scope.
- **No Synthetic Corrections:** Reviewers may never add English function words (`IS`, `AM`, `THE`, `A`) unless visually signed by the participant.

---

## 3. Optional Temporal Boundary Audit (`50–100` ELAN Utterances)

- On the `50–100` boundary-annotated subset, Annotator B audits onset/offset frame alignment on a `>=20%` subsample:
  - Target Inter-Annotator Boundary Tolerance: median `|Δt| <= 100 ms` (`<= 3 frames @ 30 fps`).
  - Zero overlapping intervals permitted for single-channel sequential tokens unless explicitly tagged as simultaneous compound hold.
  - Zero synthetic uniform divisions (`frame_count / len(glosses)`) allowed.

---

## 4. Pre-Training Manifest Release Gate

A manifest is eligible for Stage A training **only** if automated validation verifies:
1. `100%` of CTC-eligible rows satisfy `verification_status in {"verified_deaf_annotator", "verified_dual_review"}` and non-empty `canonical_ordered_isl_gloss`.
2. Zero duplicate source videos or synchronized camera views cross `train`/`val`/`test`.
3. Every utterance uses only **300-D face-free features** (`SignBridgeAI_Conversational_300D_V2_Hybrid`) with verified `fps` and `frame_count`.
