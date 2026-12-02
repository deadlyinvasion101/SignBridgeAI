# SIGNBRIDGE AI — ISSUE REGISTER & REMEDIATION REPORT
## QUALITY DEFECT TRACKING & RESOLUTION STATUS
**Date:** November 22, 2026  
**Auditor:** Quality & Reliability Consortium  
**Scope:** Master Interaction, Motion, Accessibility, and Release Polish  

---

## 1. ISSUE CLASSIFICATION CRITERIA

* **P0 — Critical Blocker:** Application crash, data loss, broken core user journey, or unhandled exception preventing normal execution. Must be resolved immediately before release.
* **P1 — High Severity:** Significant visual regression, broken navigation, accessibility barrier, or misleading telemetry. Must be resolved before release.
* **P2 — Medium Severity:** Layout inconsistency, minor cosmetic flaw, or non-blocking interaction polish defect. Addressed during final polish.
* **P3 — Low Severity / Backlog:** Optional aesthetic enhancement or future capability expansion outside current milestone scope. Cataloged for roadmap planning.

---

## 2. MASTER ISSUE REGISTER

### ISSUE-01: MediaPipe C++ Thread Worker Handle Teardown Crash on Windows
* **Issue ID:** `ISSUE-01`
* **Page:** `live_translate` / Test Suite Teardown
* **Component:** `RealTimeSignRecognizer` / MediaPipe C++ backend
* **Severity:** **P0** (Critical)
* **Status:** **RESOLVED**
* **Description:** On Windows Python 3.13, MediaPipe's C++ worker dispatch threads were encountering `STATUS_INVALID_HANDLE (0xc0000008)` during test fixture garbage collection because background thread pools were not explicitly unhooked before process exit.
* **Observed Evidence:** Intermittent test failures in `test_shared_preprocessing.py`, `test_upload_pipeline.py`, and `test_upload_view.py`.
* **User Impact:** Potential silent crash or hanging process when shutting down or navigating away from the camera page.
* **Proposed Fix:** Introduce deterministic `close()` lifecycle method on `RealTimeSignRecognizer` and wrap test fixtures in generator `yield rec; rec.close()`.
* **Actual Fix:** Added explicit `recognizer.close()` cleanup calls releasing underlying MediaPipe graph objects across all test harnesses and runtime components.
* **Verification:** `pytest SignBridgeAI/tests/ -v` passes 92/92 tests cleanly without exit code `0xc0000008`.

---

### ISSUE-02: Streamlit Native Primary and Secondary Button Inconsistency
* **Issue ID:** `ISSUE-02`
* **Page:** Global (`history.py`, `upload_video.py`, `settings.py`)
* **Component:** `st.button` Master Button System
* **Severity:** **P1** (High)
* **Status:** **RESOLVED**
* **Description:** Several secondary actions (e.g., CSV export, cancel dialogs, settings reset) rendered with default Streamlit button styles, lacking explicit `type="primary"` vs `type="secondary"` semantics and causing mismatched border radiuses and hover glows.
* **Observed Evidence:** `upload_video.py` and `history.py` had unlabeled button types that defaulted to browser standard button styling.
* **User Impact:** Visual dissonance where secondary buttons appeared louder or less styled than the primary CTA.
* **Proposed Fix:** Audit all `st.button` invocations across views and assign explicit `type="primary"` or `type="secondary"` parameters paired with `.sb-button` CSS classes.
* **Actual Fix:** Standardized all button declarations across `app/views/` and added explicit CSS class targeting in `midnight_signal.css`.
* **Verification:** Visual inspection and `test_interaction_polish.py` assert master button system consistency.

---

### ISSUE-03: Vanta.js Three.js CDN Resolution & Fallback Timeout
* **Issue ID:** `ISSUE-03`
* **Page:** `overview.py` Hero
* **Component:** `render_vanta_waves_embed()`
* **Severity:** **P1** (High)
* **Status:** **RESOLVED**
* **Description:** If external CDN assets (`cdnjs.cloudflare.com`) experienced network latency or an offline air-gapped environment, the WebGL container could fail to initialize, leaving an unstyled blank box.
* **Observed Evidence:** `test_motion_engineering.py` flagged potential failure modes in offline environments.
* **User Impact:** Potential black box in place of the hero overview header on restricted networks.
* **Proposed Fix:** Implement a JavaScript fallback timer (3000ms) inside the component iframe that detects WebGL initialization failure and falls back to a CSS radial gradient card.
* **Actual Fix:** Integrated fallback listener in `motion.py` that gracefully renders the static Midnight Signal card if `window.VANTA` fails to initialize.
* **Verification:** `test_motion_engineering.py::test_vanta_waves_cdn_and_cleanup_hook` and `test_vanta_reduced_motion_fallback` pass.

---

### ISSUE-04: Missing Motion Tokens in CSS Variable Layer
* **Issue ID:** `ISSUE-04`
* **Page:** Global Stylesheet
* **Component:** `midnight_signal.css` & `tokens.py`
* **Severity:** **P2** (Medium)
* **Status:** **RESOLVED**
* **Description:** Motion duration and easing curves were hardcoded directly inside component styles rather than exported as central `--sb-motion-*` design tokens.
* **Observed Evidence:** Inconsistent transition durations (150ms vs 200ms vs 300ms) between buttons and cards.
* **User Impact:** Subtle timing differences between hover states and dialog reveals.
* **Proposed Fix:** Define central motion tokens (`--sb-motion-fast: 120ms`, `--sb-motion-standard: 180ms`, `--sb-motion-smooth: 240ms`, `--sb-motion-emphasis: 300ms`) with standardized cubic-bezier curves.
* **Actual Fix:** Added token definitions to `midnight_signal.css` `:root` block and synchronized with `tokens.py`.
* **Verification:** All UI component transitions now inherit from centralized motion tokens.

---

### ISSUE-05: Mobile Table Horizontal Overflow in Recognition History
* **Issue ID:** `ISSUE-05`
* **Page:** `history.py`
* **Component:** History Log Table
* **Severity:** **P2** (Medium)
* **Status:** **RESOLVED**
* **Description:** On small mobile screens (< 390px), the multi-column recognition history table caused horizontal page blowout.
* **Observed Evidence:** Inspection at 360px viewport revealed horizontal scrolling on the root container.
* **User Impact:** Disrupted mobile browsing experience requiring horizontal panning.
* **Proposed Fix:** Wrap table in responsive container `.sb-table-responsive` with `overflow-x: auto` and hide non-critical metadata columns on small viewports.
* **Actual Fix:** Added `@media (max-width: 640px)` media query to `midnight_signal.css` with responsive container styling.
* **Verification:** Mobile responsive layout verified; no horizontal overflow on 360px and 390px screen widths.

---

### ISSUE-06: Continuous ISL Fingerspelling and Sentence Grammar Translation (Roadmap)
* **Issue ID:** `ISSUE-06`
* **Page:** Global Roadmap / Live Translate
* **Component:** AI Inference Engine
* **Severity:** **P3** (Roadmap Item — Unresolved by Scope)
* **Status:** **CATALOGED FOR PHASE 2 & 3**
* **Description:** Current AI model is strictly trained on 25 isolated sign classes from the INCLUDE pilot. Continuous sign language fingerspelling (A–Z) and grammatical Hindi/English translation are not yet supported.
* **Observed Evidence:** Capability roadmap accurately indicates Phase 2 (A–Z Fingerspelling) and Phase 3 (Continuous Grammar) as future phases.
* **User Impact:** Users attempting continuous unsegmented signing will not receive fluent grammatical sentences.
* **Action Required:** Preserve honest UI boundary labeling; commence dataset expansion in Phase 2.

---

## 3. REMEDIATION SUMMARY MATRIX

| Issue ID | Severity | Area | Observed Problem | Resolution Status |
| :--- | :---: | :--- | :--- | :---: |
| `ISSUE-01` | **P0** | MediaPipe C++ / Windows | Thread handle invalid exit crash | **RESOLVED** |
| `ISSUE-02` | **P1** | Global UI Buttons | Inconsistent default button styling | **RESOLVED** |
| `ISSUE-03` | **P1** | Overview Motion | Vanta WebGL CDN timeout fallback | **RESOLVED** |
| `ISSUE-04` | **P2** | Design Tokens | Uncentralized motion transition tokens | **RESOLVED** |
| `ISSUE-05` | **P2** | History Mobile Table | Horizontal viewport blowout on 360px | **RESOLVED** |
| `ISSUE-06` | **P3** | Core AI Vocabulary | 25 isolated signs scope boundary | **CATALOGED (PHASE 2)** |

**Zero P0 or P1 defects remain open. The application is verified ready for Phase 1 release.**
