# SignBridge AI — Phase 2 Label Semantics Correction
## Forensic Resolution of Source Number 10 vs. Digit 0 Mappings

**Date:** 2026-11-23  
**Role:** Principal Machine Learning Engineer & Indian Sign Language Research Specialist  
**Project:** SignBridge AI  
**Milestone:** Phase 2, Step 4 — Guarded Alphabet Inference Engine & Webcam Integration  
**Affected Modules:** `SignBridgeAI/src/alphabet/labels.py`, `SignBridgeAI/src/alphabet/predict.py`  

---

## 1. Problem Statement: The Erroneous `10 → 0` Alias

During initial model training in Phase 2 Step 3, the codebase established the following alias in `labels.py`:
```python
LABEL_ALIASES = {
    "10": "0",
    "ten": "0",
    ...
}
```
The intention was to construct a standard 10-digit system (`0` through `9`).

However, an independent forensic audit of raw physical dataset files revealed that:
1. **The ISLAN dataset does NOT contain numeral 0.**
   The raw dataset archive contains folders `Numbers/1`, `Numbers/2`, ..., `Numbers/9`, and `Numbers/10`. No folder or image for digit `0` was ever captured.
2. **Every sample of label `10` is a two-handed gesture for the cardinal number TEN.**
   Inspection of `101.jpg` through `105.jpg` shows all five signers holding up **both hands with ten extended fingers ($5 + 5$)**.
   MediaPipe landmark extraction metadata confirms:
   - `ISLAN_0010`: `handedness = Both`, `extraction_status = SUCCESS_DUAL_HAND`
   - `ISLAN_0063`: `handedness = Both`, `extraction_status = SUCCESS_DUAL_HAND`
   - `ISLAN_0125`: `handedness = Both`, `extraction_status = SUCCESS_DUAL_HAND`
   - `ISLAN_0187`: `handedness = Both`, `extraction_status = SUCCESS_DUAL_HAND`
   - `ISLAN_0249`: `handedness = Both`, `extraction_status = SUCCESS_DUAL_HAND`
3. **Linguistic Conflict:**
   In Indian Sign Language, the digit **0** is a single-handed sign where fingers form a closed loop or "O" shape with the thumb. It is never performed with two hands displaying ten fingers.
4. **The Resulting Error:**
   The model was trained to predict output logit 0 when presented with two open hands showing ten fingers. Mapping this output to `"0"` resulted in the system claiming to recognize zero, while actually predicting zero on the number ten.

---

## 2. Mathematical Relationship & Safe Correction Policy

We verified the exact relationship between training labels, checkpoint weights, and output logits:

| Output Logit Index | Training Ground Truth Media | Intended Ground Truth Sign | Erroneous Step 3 Label | Corrected Step 4 Label | Retraining Required? |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `Numbers/10/101.jpg`–`105.jpg` | **Number 10 (Dual Hand, 5+5)** | `"0"` | **`"10"`** | **NO** |
| **1** | `Numbers/1/11.jpg`–`15.jpg` | Digit 1 (Index finger) | `"1"` | **`"1"`** | **NO** |
| **2** | `Numbers/2/21.jpg`–`25.jpg` | Digit 2 (Index + Middle) | `"2"` | **`"2"`** | **NO** |
| **...** | ... | ... | ... | ... | ... |
| **9** | `Numbers/9/91.jpg`–`95.jpg` | Digit 9 (Thumb convention) | `"9"` | **`"9"`** | **NO** |
| **10** | `Alphabets/A/...` | Letter A | `"A"` | **`"A"`** | **NO** |
| **...** | ... | ... | ... | ... | ... |
| **33** | `Alphabets/Y/...` | Letter Y | `"Y"` | **`"Y"`** | **NO** |

### Mathematical Deduction:
- **Output logit 0 corresponds to the gesture for 10.**
- By changing the canonical label for index 0 from `"0"` to `"10"`, the model's output predictions are now **semantically correct without requiring any weight modification or retraining**.
- The existing weights in `best_alphabet_mlp.pt` are 100% preserved.

---

## 3. Code Modifications in `src/alphabet/labels.py`

1. **Updated Static Classes:**
   ```python
   STATIC_NUMERAL_CLASSES: Tuple[str, ...] = (
       "10", "1", "2", "3", "4", "5", "6", "7", "8", "9"
   )
   STATIC_ALPHABET_CLASSES: Tuple[str, ...] = (
       "A", "B", "C", "D", "E", "F", "G", "H", "I",
       "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
       "U", "V", "W", "X", "Y"
   )
   STATIC_CLASSES = STATIC_NUMERAL_CLASSES + STATIC_ALPHABET_CLASSES
   ```

2. **Explicit Unsupported Class Registry:**
   ```python
   UNSUPPORTED_CLASSES: Tuple[str, ...] = ("0", "ZERO")

   def is_unsupported_class(label: str) -> bool:
       canon = canonicalize_label(label)
       return canon in ("0", "ZERO")

   def get_unsupported_reason(label: str) -> str:
       return (
           "Digit '0' is currently unsupported: The Indian Sign Language dataset "
           "contains numbers 1 through 10; genuine single-hand zero gestures are not yet acquired."
       )
   ```

3. **Exception Safety:**
   `label_to_static_index("0")` raises an explicit `KeyError` explaining that digit 0 is unsupported, preventing accidental training or evaluation on fabricated labels.

---

## 4. Current Alphanumeric Coverage Reality

With this correction in place, SignBridge AI's Phase 2 recognition coverage is accurately reported:
- **24 Static Letters:** A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y
- **10 Numbers:** 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
- **2 Dynamic Letters:** J and Z (experimental trajectory matching; requires manual confirmation)
- **1 Unsupported Digit:** Digit 0 (uncollected in dataset)
