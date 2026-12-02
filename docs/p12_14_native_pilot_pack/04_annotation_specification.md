# SignBridge AI — Continuous ISL Pilot Annotation Specification (P12.14)

> **Status:** `OPERATIONAL ANNOTATION SPEC` — Aligns with P12.11 (`stage_a_continuous_supervision_schema.json`), P12.8 canonical gloss rules (`src/conversational/p12_8_vocab.py`), and P12.12 (`annotation_guideline_and_canonical_dict.json`).

---

## 1. Required Annotation & Governance Fields (`Manifest Schema`)

| Field | Requirement & Format | Governance / Quality Rule |
| :--- | :--- | :--- |
| `sample_id` | Unique clip string (e.g. `ns_pilot_s01_P01_take1_frontal`) | 1-to-1 with unique physical clip; no duplicates |
| `signer_id` | Pseudonymous code (`ns_pilot_s01` ... `ns_pilot_s05`) | Strict pseudonymity; zero names/emails/phones |
| `prompt_id` | Prompt key (e.g. `P01`–`P50`) | Maps to prompt set without dictating gloss output |
| `sentence_id` / `utterance_group_id` | Shared utterance & multi-view group key | Locks all takes/views of one sentence together |
| `raw_ordered_isl_gloss` | Space-separated observed ISL signs in temporal order | Preserved verbatim (`[UNCERTAIN:...]`, `[EMPTY]`) |
| `canonical_ordered_isl_gloss` | Audited canonical uppercase gloss sequence | Mapped via explicit dictionary only (`p12_8_vocab.py`) |
| `english_translation` | Natural English sentence meaning | Target for Stage B ONLY; **never** used as CTC gloss |
| `annotator_id` | Qualified annotator pseudonym/ID | Prefer native deaf ISL primary annotator |
| `reviewer_id` | Independent second qualified reviewer ID | Required (`100%` Stage 1; `100%` test/val + `>=25%` train) |
| `annotation_confidence` | `high` \| `medium` \| `low` \| `uncertain` | `low`/`uncertain` quarantined from training release |
| `annotation_status` | `verified` \| `verified_empty` \| `uncertain` \| `pending` | Only `verified` (or explicitly valid `verified_empty` analysis cases) pass QA; never fabricate labels |
| `gloss_timestamps` | Optional JSON/ELAN list `[ {token, start_frame, end_frame} ]` | Optional for CTC (`ordered_isl_gloss` sufficient); **never** fabricated |
| `dataset_source` / `provenance_ref` | Authoritative v2 register key (`Native_Signer_Pilot_Planned`) + source file ref | Integrated with `GovernanceRegistry` |
| `recording_consent_status`, `research_use_permission`, `model_training_permission`, `public_distribution_permission` | 4 independent permission fields (`granted` / `denied` / `restricted_internal_only` / `pending`) | Checked independently before training or sharing |

---

## 2. Mandatory Linguistic & Anti-Fabrication Rules

1. **Never Derive Gloss From English:** Do **not** strip articles/copulas from `english_translation` or `prompt_id` text to manufacture `raw_ordered_isl_gloss`.
2. **Never Treat Subtitles as Verified Glosses:** Parallel English translations remain solely in `english_translation`.
3. **Preserve Actual Signed Order:** Record signs strictly as produced sequentially in ISL (e.g., topic-comment, SOV, sentence-final WH markers).
4. **Distinguish Unknown/Uncertain vs Intentionally Empty:**
   - **Unknown / Ambiguous Sign:** Annotate `[UNCERTAIN:<description>]` and set `annotation_status = "uncertain"`; validator automatically quarantines for expert review.
   - **Intentionally Empty Clip:** Only if a clip contains zero manual signing (e.g., static pause/control take), explicitly mark `[EMPTY]` with `annotation_status = "verified_empty"` (excluded from non-blank CTC training, never confused with missing metadata).
   - **Missing Annotation:** Empty cell without `verified_empty` triggers `MISSING_ANNOTATION` block.
5. **Never Fabricate Timestamps:** Frame-level `gloss_timestamps` (`ELAN` tiers `Tier_1_Raw_ISL_Gloss`, `Tier_2_Canonical_ISL_Gloss`, `Tier_3_English_Translation`) are valuable for segmental error analysis and boundary evaluation, **but CTC training requires only verified sequence-level `canonical_ordered_isl_gloss`**. Never synthesize uniform `(duration / N)` boundaries or copy CTC Viterbi alignments as ground truth.
6. **Qualified Annotators:** Primary transcription must involve a qualified ISL annotator, prioritizing fluent native deaf signers, with independent second-reviewer audit before ingestion.
