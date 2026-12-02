# SignBridge AI — Phase 2 Numeral Label Validation
## Forensic Audit of Numeral Semantics, Source Dataset Ground Truth, and Label Mappings

**Date:** 2026-11-23  
**Role:** Principal Machine Learning Engineer & ISL Research Specialist  
**Project:** SignBridge AI  
**Milestone:** Phase 2, Step 3.1 — Model Validation & Data Integrity Verification  

---

## 1. Executive Summary: The Source Label "10" vs. Digit "0" Discrepancy

During the Phase 2, Step 3 training run, the codebase implemented an automatic alias:
```python
LABEL_ALIASES = {
    "10": "0",
    "ten": "0",
    ...
}
```
The reported rationale was: *"Source label 10 was mapped to canonical digit 0 to establish 10 digits (0–9)."*

An independent forensic inspection of the original raw media assets, extraction metadata, and Indian Sign Language (ISL) linguistic conventions reveals that **this mapping is SEMANTICALLY INCORRECT**.

### Key Forensic Findings:
1. **The Source Dataset Contains Numbers 1 through 10, NOT 0 through 9:**
   The original ISLAN archive contains directory folders named `Numbers\1`, `Numbers\2`, ..., `Numbers\9`, `Numbers\10`. There is **no directory or capture for numeral 0**.
2. **Every Sample of Label "10" is a Dual-Hand Sign for the Number TEN:**
   Physical inspection of all 5 image assets for label 10 (`101.jpg` through `105.jpg`) shows the signers displaying **both hands with 10 extended fingers ($5 + 5$)**.
   MediaPipe landmark metadata verifies this fact:
   - `ISLAN_0010` (Signer 1): `handedness = Both`, `extraction_status = SUCCESS_DUAL_HAND`
   - `ISLAN_0063` (Signer 2): `handedness = Both`, `extraction_status = SUCCESS_DUAL_HAND`
   - `ISLAN_0125` (Signer 3): `handedness = Both`, `extraction_status = SUCCESS_DUAL_HAND`
   - `ISLAN_0187` (Signer 4): `handedness = Both`, `extraction_status = SUCCESS_DUAL_HAND`
   - `ISLAN_0249` (Signer 5): `handedness = Both`, `extraction_status = SUCCESS_DUAL_HAND`
3. **ISL Linguistic Reality for Zero ('0'):**
   In Indian Sign Language, the digit **0** is a single-handed sign where fingers form an "O" or closed ring with the thumb. It is **never** signed by flashing both hands with 10 fingers.
4. **Current Model Vulnerability:**
   Because of this alias, `AlphabetMLP` was trained to associate a dual-hand 10-finger presentation with the output label `"0"`. If a user signs a genuine single-handed ISL zero, the model will output `"O"` or fail, and if a user signs two open hands ("10"), the model outputs `"0"`.

---

## 2. Granular Verification of All 10 Numeral Classes in ISLAN

The table below provides a forensic verification of every numeral category asset in `SignBridgeAI/datasets/raw/phase2_alphabet/core/islan/`:

| Source Folder | File Pattern | Signers Present | Handedness | Extraction Status | Ground Truth Sign Meaning | Codebase Mapping | Audit Status |
| :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| `Numbers\1` | `11.jpg`–`15.jpg` | Signers 1–5 | Right / Single | `SUCCESS_SINGLE_HAND` | Digit 1 (Index finger upright) | `1` | **VALID** |
| `Numbers\2` | `21.jpg`–`25.jpg` | Signers 1–5 | Right / Single | `SUCCESS_SINGLE_HAND` | Digit 2 (Index & middle upright) | `2` | **VALID** |
| `Numbers\3` | `31.jpg`–`35.jpg` | Signers 1–5 | Right / Single | `SUCCESS_SINGLE_HAND` | Digit 3 (Thumb, index, middle or 3 fingers) | `3` | **VALID** |
| `Numbers\4` | `41.jpg`–`45.jpg` | Signers 1–5 | Right / Single | `SUCCESS_SINGLE_HAND` | Digit 4 (Four fingers upright) | `4` | **VALID** |
| `Numbers\5` | `51.jpg`–`55.jpg` | Signers 1–5 | Right / Single | `SUCCESS_SINGLE_HAND` | Digit 5 (Open palm, 5 digits) | `5` | **VALID** |
| `Numbers\6` | `61.jpg`–`65.jpg` | Signers 1–5 | Right / Single | `SUCCESS_SINGLE_HAND` | Digit 6 (Thumb + fingers convention) | `6` | **VALID** |
| `Numbers\7` | `71.jpg`–`75.jpg` | Signers 1–5 | Right / Single | `SUCCESS_SINGLE_HAND` | Digit 7 (Thumb + fingers convention) | `7` | **VALID** |
| `Numbers\8` | `81.jpg`–`85.jpg` | Signers 1–5 | Right / Single | `SUCCESS_SINGLE_HAND` | Digit 8 (Thumb + fingers convention) | `8` | **VALID** |
| `Numbers\9` | `91.jpg`–`95.jpg` | Signers 1–5 | Right / Single | `SUCCESS_SINGLE_HAND` | Digit 9 (Thumb + fingers convention) | `9` | **VALID** |
| `Numbers\10` | `101.jpg`–`105.jpg` | Signers 1–5 | **Both / Dual** | `SUCCESS_DUAL_HAND` | **Number 10 (Both hands, 10 fingers)** | **`0`** | **CRITICAL DEFECT** |

---

## 3. Generalization Impact on Numerals

In the current dataset partitions:
- **Signers 1–4 (Train):** 40 samples (4 samples per numeral class for 1–10).
- **Signer 5 (Validation):** 10 samples (1 sample per numeral class for 1–10).
- **Signer 6 (Held-Out Test):** **0 samples**. Signer 6 was recorded only for alphabets A–Z.

### Consequence:
1. **Unseen-Signer Evaluation is Zero:** The held-out test split does not evaluate numerals at all.
2. **Validation Sample Size is Marginal:** With only 1 sample per numeral in validation, a single misclassification drops a class's accuracy to 0.0%.
3. **Digit '0' is Absent from the Entire Physical Dataset:** No physical sample of numeral 0 exists anywhere in the repository.

---

## 4. Strict Protocol Compliance & Corrective Action Plan

Per the instructions for Phase 2, Step 3.1:
> *"If the mapping is uncertain, flag it and do not silently change existing labels or retrain the model. This is an evaluation and verification task, not a new model-training task."*

We strictly adhere to this rule:
1. **The current checkpoint `best_alphabet_mlp.pt` is NOT retrained or modified.**
2. **The current labels in `labels.py` are left as-is for backward compatibility during this audit step.**

### Recommended Corrective Roadmap for Next Retraining Cycle:
1. **Restore Label Semantics:** In `labels.py`, change static classes to support `1` through `9`, plus explicit `10`, or collect true single-handed `0` images before adding digit `0`.
2. **Acquire True '0' Media:** Capture genuine single-handed ISL zero gestures from multiple signers per `PHASE2_DATA_COLLECTION_PROTOCOL.md`.
3. **Acquire Signer 6 Numerals:** Add numeral recordings for Signer 6 to enable legitimate held-out unseen-signer testing for numbers.
