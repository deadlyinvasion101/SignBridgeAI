# SignBridge AI — Phase 2 Dataset Legal & License Audit
## Forensic Intellectual Property, Usage Rights, and Compliance Audit for Alphanumeric Data

**Date:** 2026-11-22  
**Role:** Principal ML Engineer & Dataset Compliance Auditor  
**Project:** SignBridge AI  
**Scope:** Phase 2 ISL Alphanumeric Datasets  

---

## 1. Compliance Principles & Engineering Rules

To ensure SignBridge AI maintains unimpeachable academic integrity, legal compliance, and commercial viability, all dataset acquisitions must satisfy strict governance rules:

1. **No Silent License Ignorance:** Any research-only, non-commercial, or restrictive clause published on a dataset page must be strictly documented and honored.
2. **Zero Redistribution of Raw Assets:** Raw dataset images and videos acquired from third-party repositories must **never be committed to public Git repositories** or redistributed without explicit authorization. Only extracted mathematical landmark features or trained model weights may be shared.
3. **Attribution Guarantee:** All papers, models, documentation, and user-facing evaluation views must attribute the original researchers, citing their permanent Digital Object Identifiers (DOIs).
4. **License Conflict Resolution:** When a dataset page states an open-source license (e.g., CC BY 4.0) alongside a conflicting restrictive clause (e.g., "for research purposes only"), the dataset must be treated under the **most restrictive interpretation** and excluded from core production training.

---

## 2. Comprehensive Legal & Licensing Audit Table

| Dataset Identifier | Dataset Name & DOI | Dataset Owner / Institution | Original Declared License | Research-Only Clause? | Commercial Use Permitted? | Redistribution Permitted? | Attribution Requirement | Legal Status in SignBridge AI |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Dataset A (ISLAN)** | ISLAN Dataset<br>`10.17632/rc349j45m5.1` | Dr. R. Elakkiya & E. Rajalakshmi<br>(Mendeley Data) | **Creative Commons Attribution 4.0 International (CC BY 4.0)** | **NO** (Clean open access) | **YES** (Permissible under CC BY 4.0) | **YES** (With proper attribution) | Formal academic citation of paper and DOI in publications/docs. | **APPROVED FOR CORE PRODUCTION (Tier S)** |
| **Dataset B (Static 102k)** | Static Gestures of ISL<br>`10.17632/7tsw22y96w.1` | B.B.G. Animesh Singh, S.K. Singh, A. Mittal<br>(CCET Chandigarh) | **CC BY 4.0** *(in metadata)*<br>**CONFLICTING DUAL-STATEMENT** | **YES**<br>Text states: *"This dataset is created for research purposes only."* | **AMBIGUOUS / HIGH RISK**<br>(Dual clause conflicts with commercial open-source) | **RESTRICTED**<br>(Cannot be bundled in commercial releases) | Formal citation of authors and CCET Chandigarh. | **RESTRICTED BENCHMARK ONLY (Tier B)**<br>Excluded from Core Training. |
| **Dataset C (Multimodal)** | Multimodal ISL Dataset<br>`10.17632/2tj6c7pzfk.2` | S. Hambir, V. Khandagale, M. Cherian, S. Gaikwad<br>(VIIT Pune) | **Creative Commons Attribution 4.0 International (CC BY 4.0)** | **NO** (Standard CC BY 4.0) | **YES** (Permissible under CC BY 4.0) | **YES** (With proper attribution) | Formal citation of Hambir et al. (2024) and DOI. | **APPROVED FOR SUPPLEMENTARY BENCHMARK (Tier A)** |
| **Dataset D (Complex BG)** | ISL Complex Background<br>`10.14569/IJACSA.2013.040226` | Dr. Joyeeta Singha & Dr. Karen Das<br>(Gauhati Univ. / ADBU) | **NONE (Unreleased / Proprietary)** | **YES** (Internal academic corpus) | **NO** | **NO** | N/A (Cannot be legally acquired). | **REJECTED (Tier C)**<br>Not publicly accessible. |
| **Dataset E.1 (ISLRTC)** | ISL Manual Alphabet Standard<br>`islrtc.nic.in` | ISLRTC, Ministry of Social Justice & Empowerment, Govt of India | **Government Educational Reference** | **NO** (Public educational resource) | Reference only | Educational usage | Attribute ISLRTC Govt of India. | **LINGUISTIC REFERENCE ONLY**<br>(Not an ML dataset). |
| **Dataset E.3 (ISL-FS)** | Continuous Fingerspelling<br>`kirandevraj/ISL-Fingerspelling` | K. Devraj et al., IIIT Hyderabad & ISH News | **Research / Academic (Broadcast media derivative)** | **YES** (Derivative of broadcast news) | **NO** (Fair use for research only) | **NO** (Derived from copyright video) | Attribute Devraj et al. (ACL/LREC 2024). | **RESERVED FOR PHASE 3 RESEARCH** |
| **Dataset E.4 (Kaggle)** | Indian Sign Language (ISLRTC referred) | Atharva Dumbre (Kaggle user) | **CC0: Public Domain** | **NO** | **YES** | **YES** | Not strictly required, but good practice. | **EVALUATION USE ONLY (Tier B)** |

---

## 3. Forensic Analysis of Dataset B's Dual-License Conflict

### 3.1 The Conflict
On Mendeley Data, repository page `https://data.mendeley.com/datasets/7tsw22y96w/1` displays:
1. In the platform metadata sidebar: `Licence: CC BY 4.0`.
2. In the publisher-provided description text:
   > *"This dataset is created for research purposes only. It contains over 102,000 images representing static gestures..."*

### 3.2 Legal Assessment under Open-Source & Copyright Law
* Under standard intellectual property law, when a licensor attaches an explicit restrictive qualification ("for research purposes only") in the text of the offer, courts and compliance teams treat that restriction as a condition limiting the scope of the license grant.
* In open-source software (OSS) and permissive AI distributions (e.g., Apache 2.0 or MIT), integrating a dataset with a "research-only" restriction infects downstream derivative models, preventing commercial deployment, enterprise distribution, or patent protection.
* **SignBridge AI Compliance Decision:**
  - Dataset B is classified as **RESTRICTED**.
  - Its raw images will **NOT** be downloaded into the active training environment.
  - It will **NOT** be used to train weights shipped with SignBridge AI.
  - It is cataloged in `SignBridgeAI/datasets/raw/phase2_alphabet/restricted/static_isl_102k/README.md` strictly as a reference benchmark for comparative literature analysis.

---

## 4. Formal Attribution Records for Selected Datasets

In compliance with the attribution mandates of CC BY 4.0 for our selected datasets, the following citations are codified:

### Primary Dataset Attribution (ISLAN):
```bibtex
@misc{elakkiya2021islan,
  author = {Elakkiya, R. and Rajalakshmi, E.},
  title = {Dataset on Indian Sign Language (ISLAN) for Alphabets and Numbers},
  year = {2021},
  publisher = {Mendeley Data},
  version = {1},
  doi = {10.17632/rc349j45m5.1},
  url = {https://data.mendeley.com/datasets/rc349j45m5/1}
}
```

### Supplementary Dataset Attribution (Multimodal VIIT):
```bibtex
@misc{hambir2024multimodal,
  author = {Hambir, Shubham and Khandagale, Vivek and Cherian, Merlin and Gaikwad, Sachin},
  title = {Multimodal Indian Sign Language Dataset},
  year = {2024},
  publisher = {Mendeley Data},
  version = {2},
  doi = {10.17632/2tj6c7pzfk.2},
  url = {https://data.mendeley.com/datasets/2tj6c7pzfk/2}
}
```

---

## 5. Compliance Sign-Off

* **Core Pipeline License Purity:** 100% clean CC BY 4.0 open access.
* **Commercial Viability:** Fully preserved by excluding Dataset B from training.
* **Repository Safety:** Raw `.zip`, `.jpg`, and `.mp4` binaries are isolated in `datasets/raw/` and excluded via `.gitignore` from Git tracking.
* **Audit Result:** **PASSED**.
