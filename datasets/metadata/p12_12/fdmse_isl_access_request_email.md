# Revised FDMSE-ISL Academic Access Request Email (Ready for User Review)

> **Status:** `READY_FOR_USER_REVIEW_AND_MANUAL_SEND` — **Not sent automatically.** User / faculty advisor must insert institutional details and send manually when ready. Never claim approved access or scrape/download protected assets without written RKMVERI authorization.

---

**To:** Dr. Soumitra Samanta (`soumitra.samanta@gm.rkmvu.ac.in`), Department of Computer Science (`cs@gm.rkmvu.ac.in`)  
**Cc:** Faculty of Disability Management and Special Education (FDMSE), RKMVERI Coimbatore (`fdmse@cbe.rkmvu.ac.in`), `[Faculty Advisor Institutional Email]`  
**Subject:** Academic Research Request for FDMSE-ISL Dataset Access — SignBridge AI (B.Tech CSE Project, Non-Commercial)

Dear Dr. Samanta and the RKMVERI / FDMSE ISL Research Team,

I hope this message finds you well. I am a final-year **B.Tech Computer Science & Engineering** student at **`[University / Institute Name]`** conducting an academic capstone project titled **SignBridge AI**, under the supervision of **`[Faculty Advisor Name, Designation]`**. I am writing to respectfully request non-commercial academic research access to the **FDMSE-ISL Dataset** (`40,033` multi-view videos spanning `2,002` Indian Sign Language signs across `20` native deaf signers), listed at `https://cs.rkmvu.ac.in/~isl/isl-dataset/`. During our recent review, the dataset webpage returned a temporary `HTTP 503 Service Unavailable` response, so I am reaching out directly via departmental channels.

### 1. Project Context & Motivation (`SignBridge AI`)
SignBridge AI investigates **signer-independent Indian Sign Language recognition and continuous ISL-to-English gloss grounding** strictly for assistive accessibility research and educational evaluation. Our controlled baseline studies on public datasets (`ISL-CSLTR` and `ISLVT`) revealed poor generalization to unseen native deaf signers (`84.68%`–`89.19%` token error rate), largely due to minimal native deaf signer diversity and single-view training bias. Access to **FDMSE-ISL** would enable rigorous multi-native-signer isolated lexical pretraining and view-invariance benchmarking (`frontal`, `left`, and `right` views at `60 fps`).

### 2. Proposed Feature Extraction & Strict Face-Free Privacy Safeguards
If approved, all downstream model training and evaluation will follow a **strictly face-free kinematic representation** (`SignBridgeAI_Conversational_300D_V2_Hybrid`):
- **Permitted Inputs Only:** `8` upper-body skeletal landmarks (shoulders, elbows, wrists, hips) plus `21` left-hand and `21` right-hand landmarks (`50` landmarks × 3 + `150` temporal velocity deltas = `300-D` normalized coordinates).
- **Zero Facial Feature Extraction:** **No** MediaPipe Face Mesh, **no** nose, eyes, lips, facial geometry, or raw RGB pixels will be extracted into model training tensors.
- **Role in Pipeline:** FDMSE-ISL would be used **strictly for future isolated multi-signer visual pretraining and view-invariant representation research** (separate from continuous sentence CTC training).

### 3. Signer-Disjoint Evaluation Intent
We will strictly respect RKMVERI's signer-independent experimental design (`10` train / `2` validation / `8` test native deaf signers, or the official documented subject split), ensuring **zero signer overlap** and **zero cross-split leakage across synchronized camera views**.

### 4. Licensing, Governance & Attribution Commitments
We formally commit to:
1. **Strictly non-commercial academic research use only** (no commercial productization, API hosting, or resale).
2. **Encrypted local-only storage** with **zero public redistribution, mirroring, or third-party sharing** of any raw FDMSE-ISL videos or participant frames.
3. **Full scholarly citation** of RKMVERI / FDMSE dataset creators and publications in all B.Tech thesis reports and repository documentation.

Could you kindly share the current portal status and any institutional End User License Agreement (EULA) or faculty endorsement form required for us to sign and submit?

Thank you very much for your pioneering work supporting ISL accessibility and Deaf community technology research.

Warm regards,  

**[Your Full Name]**  
B.Tech Computer Science & Engineering (`[Roll Number / Batch]`)  
**[Department & University Name]**  
**Email:** `[Your Institutional Email]`  
**Faculty Advisor:** `[Advisor Name, Title, Department, Institutional Email]`
