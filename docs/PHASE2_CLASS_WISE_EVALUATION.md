# SignBridge AI — Phase 2 Class-Wise Evaluation
## Exhaustive Granular Performance Audit Across All 34 Static Classes

**Date:** 2026-11-23  
**Role:** Principal Machine Learning Engineer & Model Evaluation Specialist  
**Project:** SignBridge AI  
**Milestone:** Phase 2, Step 3.1 — Model Validation & Generalization Audit  
**Model Under Test:** `AlphabetMLP` (`best_alphabet_mlp.pt`, 21,122 parameters)  

---

## 1. Complete 34-Class Evaluation Matrix

The table below reports exact sample counts, classification metrics, and failure modes across the three strict signer partitions:
- **Train Split:** Signers 1–4 ($N=232$ total static samples across 34 classes)
- **Validation Split:** Signer 5 ($N=58$ total static samples across 34 classes)
- **Held-Out Test Split:** Signer 6 ($N=48$ total static samples across 24 alphabet classes; **0 numeral samples**)

> [!CRITICAL]
> **Zero Untested Metric Fabrication:**
> Classes with zero samples in the held-out test split (all 10 numerals) are explicitly marked as **`UNTESTED`**. No inferred or synthetic metrics are reported for untested classes.

| Class | Category | Train N | Val N | Test N | Train Top-1 | Val Top-1 | Val Top-3 | Val Prec | Val Rec | Val F1 | Val Confusions | Test Top-1 | Test Top-3 | Test Prec | Test Rec | Test F1 | Test Confusions |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | Numeral | 4 | 1 | 0 | 100.0% | 100.0% | 100.0% | 50.0% | 100.0% | 66.7% | None | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` |
| **1** | Numeral | 4 | 1 | 0 | 50.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` |
| **2** | Numeral | 4 | 1 | 0 | 0.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | V | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` |
| **3** | Numeral | 4 | 1 | 0 | 25.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | W | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` |
| **4** | Numeral | 4 | 1 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | W | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` |
| **5** | Numeral | 4 | 1 | 0 | 25.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` |
| **6** | Numeral | 4 | 1 | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` |
| **7** | Numeral | 4 | 1 | 0 | 75.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | O | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` |
| **8** | Numeral | 4 | 1 | 0 | 25.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` |
| **9** | Numeral | 4 | 1 | 0 | 75.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | 0 | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` | `UNTESTED` |
| **A** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | T |
| **B** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None |
| **C** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 33.3% | 100.0% | 50.0% | None | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | O |
| **D** | Alphabet | 8 | 2 | 2 | 100.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | C | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | O |
| **E** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | Y |
| **F** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None |
| **G** | Alphabet | 8 | 2 | 2 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | O | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | Q |
| **H** | Alphabet | 8 | 2 | 2 | 75.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 100.0% | 100.0% | 50.0% | 100.0% | 66.7% | None |
| **I** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None |
| **K** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None |
| **L** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None |
| **M** | Alphabet | 8 | 2 | 2 | 75.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None |
| **N** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | S |
| **O** | Alphabet | 8 | 2 | 2 | 100.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | C | 100.0% | 100.0% | 33.3% | 100.0% | 50.0% | None |
| **P** | Alphabet | 8 | 2 | 2 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | O | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | Q |
| **Q** | Alphabet | 8 | 2 | 2 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | O | 100.0% | 100.0% | 33.3% | 100.0% | 50.0% | None |
| **R** | Alphabet | 8 | 2 | 2 | 50.0% | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | U | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | V |
| **S** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 100.0% | 100.0% | 50.0% | 100.0% | 66.7% | None |
| **T** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 100.0% | 100.0% | 50.0% | 100.0% | 66.7% | None |
| **U** | Alphabet | 8 | 2 | 2 | 50.0% | 100.0% | 100.0% | 50.0% | 100.0% | 66.7% | None | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None |
| **V** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 66.7% | 100.0% | 80.0% | None | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% | H |
| **W** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 50.0% | 100.0% | 66.7% | None | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None |
| **X** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | D |
| **Y** | Alphabet | 8 | 2 | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | None | 100.0% | 100.0% | 50.0% | 100.0% | 66.7% | None |

---

## 2. Granular Diagnostic Findings

### 2.1 The Untested Numeral Reality
- **Source Dataset Gap:** The original ISLAN dataset includes numerals only for Signers 1 through 5. Signer 6 contains zero numeral samples.
- **Consequence:** In the held-out test split, exactly **0 numeral samples exist**.
- **Audit Verdict:** While numerals show 50.0% Top-1 on validation (Signer 5, 5/10 correct), **zero-shot unseen-signer generalization on numerals is completely unverified**. It is mathematically invalid to claim that the model generalizes to unseen signers on numerals 0–9.

### 2.2 Perfect Performers on Unseen Held-Out Test (Signer 6)
Fourteen alphabet classes achieved **100% Top-1 Accuracy** on the zero-shot unseen test signer:
- **B, F, H, I, K, L, M, O, Q, S, T, U, W, Y** (14 classes $\times$ 2 samples = 28 correct predictions out of 48 = 58.33%).
These signs exhibit distinct, open finger geometries that are resilient to perspective distortion.

### 2.3 The Top-3 Candidate Cushion
Twenty-one out of twenty-four alphabet classes achieved **100% Top-3 Accuracy** on the held-out test split:
- Overall Top-3 on Signer 6 is **87.50%** (42 / 48).
- The only classes completely missing from Top-3 were **N** (predicted S), **R** (predicted V), and **X** (predicted D).
- **Engineering Implication:** In an interactive webcam keyboard or typing interface, providing the user with Top-3 predictions enables successful recognition in **87.5% of keystrokes**, even before addressing the orientation domain shift.
