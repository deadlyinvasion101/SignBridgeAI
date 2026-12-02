# SignBridge AI — Dataset Attribution, Modification Disclosure & License Templates (P12.12.1)

> **Non-Legal-Advice Notice:** These attribution templates follow the exact verified metadata and Creative Commons / institutional requirements recorded on `2026-11-25`. Verify model-weight licensing independently before any public checkpoint release.

---

## 1. Confirmed Open `CC BY 4.0` Corpora (`Attribution + Modification Disclosure`)

### A. `ISL-CSLTR`
- **Cite As:** R. Elakkiya, B. Natarajan (2021). *"ISL-CSLTR: Indian Sign Language Dataset for Continuous Sign Language Translation and Recognition"*, Mendeley Data, V1, DOI: `10.17632/kcmpdxky7p.1`.
- **License Notice:** Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Modification Disclosure Template:** *"We extracted face-free `SignBridgeAI_Conversational_300D_V2_Hybrid` kinematic arrays from the `663` verified sentence sequences, applied explicit audited gloss alias canonicalization (`DONOT -> DO NOT`, typo fixes), and excluded `24` unmapped MP4s and `1,036` word-level frames to preserve signer-disjoint evaluation."*

### B. `ISLVT`
- **Cite As:** P. Waghmare, A. Deshpande (2024). *"Indian Sign Language Video and Text dataset for sentences (ISLVT)"*, Mendeley Data, V1, DOI: `10.17632/98mzk82wbb.1`.
- **License Notice:** Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Modification Disclosure Template:** *"We removed `5` exact SHA256 duplicate `.mov` files (`152 -> 147` unique videos across `78` sentences), grouped dual frontal/side camera views under shared sentence splits, standardized Marathi/English gloss typos via explicit lookup rules, and extracted `300-D` V2 face-free features."*

### C. `INCLUDE`
- **Cite As:** A. Sridhar, R. G. Ganesan, P. Kumar, M. M. Khapra (2020). *"INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition"*, ACM Multimedia 2020, DOI: `10.1145/3394171.3413528` (Zenodo `4010759`).
- **License Notice:** Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Modification Disclosure Template:** *"We selected a `54`-class isolated vocabulary subset (`975` videos) aligned to Stage A lexical tokens and converted videos into `300-D` face-free coordinate arrays."*

---

## 2. Non-Commercial / ShareAlike / Separated Continuous Resources

### D. `ISL-FS / ISL-FS-Dense` (`CC BY-NC 4.0`)
- **Cite As:** R. Kirandevraj, V. K. Kurmi, V. P. Namboodiri, C. V. Jawahar (2025/2026). *Continuous Fingerspelling Dataset for Indian Sign Language* (WSLP @ AACL-IJCNLP 2025) & *Dense Frame Annotations for Low-Resource ISL Fingerspelling Recognition* (ICPR 2026). Repository: `https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling`.
- **License & Restriction Notice:** Annotation files are used non-commercially under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Underlying `automatic_segments_*` videos are not distributed and remain governed by upstream `iSign` / rightsholder terms.

### E. `Exploration-Lab/iSign` (`CC BY-NC-SA 4.0`), `pedroodb/glosl-isl` (`CC BY-NC 4.0` Mirror), & `Exploration-Lab/ISLTranslate`
- **Cite All Five Specified Papers (per GloSL Card) + Provenance:**
  - Joshi et al. (Findings of ACL 2024, `iSign`, `arXiv:2407.05404`), Joshi et al. (Findings of ACL 2023, `ISLTranslate`), Joshi et al. (EMNLP 2022, `CISLR`), PoseStitch-SLT (EMNLP 2025), WSLP 2025 overview, plus `pedroodb/glosl-isl` (`glosl-splits-v1`, commit `74579554`).
- **Modification & Rights Disclosure:** *"Local `annotations.csv` (`126,846` rows) and `5,064` `.pose` arrays match `pedroodb/glosl-isl` (`glosl-splits-v1`); `SignBridgeAI` drops all `468` MediaPipe face landmarks to retain strictly face-free `300-D` V2 inputs. Because `Exploration-Lab/iSign` carries `CC BY-NC-SA 4.0` + gated no-reupload terms while `pedroodb/glosl-isl` states `CC BY-NC 4.0` (`reupload_ok: public-nc-sa`), any external release of models/derivatives requires independent NC/SA license review."*

### F. `ISH-NEWS` (`CC BY-NC-ND 4.0` Article Only — Separate Data/Video Rights Unresolved)
- **Scholarly Citation Only:** R. Damdoo, P. Kumar, R. Gogoi (2026). *"End-to-end sentence-level Indian sign language translation with ISH-NEWS dataset and transformer model"*, *Scientific Reports*, 16, 32549, DOI: `10.1038/s41598-026-60893-0`.
- **Disclosure:** Article licensed [CC BY-NC-ND 4.0](http://creativecommons.org/licenses/by-nc-nd/4.0/) (no adapted derivatives of article); GDrive annotations/splits/scripts and Zenodo `10.5281/zenodo.21027046` have unresolved licenses, and raw ISH News broadcast videos are copyrighted and non-redistributable.

### G. `FDMSE-ISL` (`Written Approval & EULA Required`)
- **Attribution Notice (Contingent Upon Written Approval):** Credit RKMVERI Department of Computer Science & FDMSE Coimbatore (`https://cs.rkmvu.ac.in/~isl/isl-dataset/`) and all publications mandated under the approved institutional EULA.

### H. `Native-Signer Pilot` (`No Open-Source License — Participant Consent Pending`)
- **Attribution Notice:** Acknowledge anonymized Native Deaf and CODA/Interpreter contributors solely in accordance with signed participant consent and IRB guidelines.
