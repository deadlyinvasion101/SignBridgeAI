# SignBridge AI — Native-Signer Continuous ISL Collection Pilot Protocol (Phase 12.12)

> **Status:** `PLANNED_OPERATIONAL_PROTOCOL_ONLY` — Zero participant recordings have been collected in Phase 12.12. No model training is authorized in this phase.

---

## 1. Cohort Composition & Scale Targets

- **Target Cohort Size:** **4 to 5 consenting adult signers** (`>=18` years old):
  - **Preferred composition:** `4` native deaf ISL signers + `1` CODA or certified ISL interpreter (`5` total).
  - **Minimum acceptable composition:** `3` native deaf ISL signers + `1` CODA or certified ISL interpreter (`4` total). If only `3` native deaf signers participate, all downstream reports **must explicitly disclose limited native-signer diversity in `train`** under Protocol A.
- **Prompt Set:** `50` everyday conversational sentence prompts (see [candidate_conversational_prompts_50.csv](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/datasets/metadata/p12_12/candidate_conversational_prompts_50.csv)), balanced across `10` functional communication domains (`5` prompts per domain, mixing `25` short and `25` multi-clause prompts).
- **Takes & Utterance Yield:**
  - `1–2` natural takes per signer and prompt (`1` mandatory + `1` natural alternate/repetition where time permits).
  - `4 signers × 50 prompts × 1.5 takes = ~300` primary utterances; `5 signers × 50 prompts × 1.5 takes = ~375` utterances (target envelope: **`250–400` clean utterances**).
  - If an optional synchronized secondary camera (`30°–45°` oblique) is used, `250–400` utterances yield `500–800` video files, but **synchronized views always count as 1 logical utterance** and stay locked in the same evaluation split.

---

## 2. Natural ISL Elicitation Rules (Anti-Translation Bias)

1. **Concept-First Elicitation:** Show the signer the prompt scenario/English meaning beforehand in an orientation briefing (with ISL video explanation if preferred). Never ask signers to follow English word-for-word order ("Signed Exact English").
2. **Preserve Natural ISL Grammar:** Allow natural SOV / topic-comment order, omitted copulas (`is/am/are`), non-manual markers, spatial indexing, and question-final WH signs.
3. **Zero Pre-Assumed Glosses:** Prompt design hints (`expected_theme_gloss_hints_for_prompt_design_only`) exist solely to ensure prompt diversity across Stage A lexical items; **actual observed signing strictly determines `raw_ordered_isl_gloss`**.
4. **Minimum Clip Duration Target:** Aim for complete natural signing cadence (`2.5–8.0 s` / `75–240` frames at `30 fps`), avoiding the truncated `~1.1 s` framing artifacts seen in `ISL-CSLTR`.

---

## 3. Dual Independent Evaluation Separation

Two independent manifest files will be derived from the verified corpus:
- **Protocol A (Unseen-Signer):** Substantially overlapping prompts across signers; `~60%` of signers in `train`, `1` completely held-out signer in `val`, `1` completely held-out native deaf signer in `test`.
- **Protocol B (Unseen-Sentence):** Global `70% / 15% / 15%` partition by `sentence_prompt_id` (`35 / 7 / 8` prompts), locking all takes and synchronized views together.
- Metrics for Protocol A and Protocol B must **never** be averaged into one headline figure.

---

## 4. Ethics, Consent & Face-Free Downstream Pipeline

- Participants receive full written and **ISL-accessible study explanations**, sign informed consent before recording, and retain an unconditional **right of withdrawal** prior to release.
- Raw video files (which contain faces for linguistic/non-manual review during ELAN annotation) remain stored **strictly locally with encrypted/restricted access** for authorized annotation and QA only.
- Downstream ML models **never ingest facial imagery or facial landmarks**: only the established **300-D face-free representation** (`SignBridgeAI_Conversational_300D_V2_Hybrid`: 8 upper-body pose landmarks `[11,12,13,14,15,16,23,24]` + 21 left hand + 21 right hand × 3 + 150 velocities; zero Face Mesh, zero nose, zero eyes/lips).
