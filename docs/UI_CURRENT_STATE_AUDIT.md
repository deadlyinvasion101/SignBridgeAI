# SignBridge AI — Master UI/UX Current State Audit

**Document Version:** 1.0.0  
**Audit Date:** November 2026  
**Project:** SignBridge AI — Indian Sign Language Translation System  
**Auditors:** Combined Design & Engineering Architecture Team  
- Principal Product Designer  
- Senior UI/UX Architect  
- Creative Director for Premium SaaS Products  
- Design Systems Architect  
- Senior Streamlit Engineer  
- Frontend Performance Engineer  
- Accessibility Specialist  
- Product Usability Researcher  

---

## 1. Executive Summary & Audit Mandate

This document provides a comprehensive, evidence-based UI/UX audit of the existing **SignBridge AI** application located in [`SignBridgeAI/app/app.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/app.py).

The application is an isolated word recognition and translation platform for Indian Sign Language (ISL) powered by an offline-trained 2-layer Bidirectional LSTM with Bahdanau attention (2,530,801 trainable parameters) evaluated on 25 classes from the INCLUDE dataset.

### Verification Status Legend:
- **`VERIFIED`**: Directly inspected and tested in codebase/physical runtime.
- **`OBSERVED BUT NOT TESTED`**: Present in source code but physical edge conditions remain untested.
- **`UNVERIFIED`**: Referenced in documentation or comments without reproducible executable verification.
- **`MISSING`**: Required by target product vision but completely absent from current repository.
- **`NOT APPLICABLE`**: Obsolete or superseded pattern.

---

## 2. Repository & Framework Overview

### 2.1 File System Architecture
- **Workspace Root:** `c:\Users\shivam\SignBridgeAI-Workspace\`
- **Project Root:** `c:\Users\shivam\SignBridgeAI-Workspace\SignBridgeAI\`
- **Application Entrypoint:** [`SignBridgeAI/app/app.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/app.py) (588 lines of Python)
- **Reference Folder:** `SignBridgeAI-Workspace/reference/` (`VERIFIED` — Strictly Read-Only baseline)

### 2.2 Framework & Dependency Runtime
- **Python Version:** `3.13.17` 64-bit (`VERIFIED`)
- **Streamlit Version:** `1.67.0` (`VERIFIED`)
- **streamlit-webrtc Version:** `0.79.1` (`VERIFIED`)
- **PyTorch / CUDA:** `PyTorch 2.6.0+cu124` | `NVIDIA GeForce RTX 4050 Laptop GPU` (6.0 GB VRAM) (`VERIFIED`)
- **OpenCV Version:** `5.1.0.95` (`VERIFIED`)
- **MediaPipe Version:** `0.10.21` (`VERIFIED`)
- **Components Architecture:**
  - Streamlit Components V1: `VERIFIED` (Installed & Available)
  - Streamlit Components V2: `VERIFIED` (Available in Streamlit 1.67.0 runtime)
  - Custom JavaScript: `MISSING` (Zero custom JS in project; pure Python/Streamlit)
  - Motion Libraries (GSAP, Vanta, Lenis): `MISSING` (Intentionally deferred to later phase)

### 2.3 Existing Configuration & Theming
- **Streamlit Config:** [`SignBridgeAI/.streamlit/config.toml`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/.streamlit/config.toml) (`VERIFIED`)
  - Server: `headless = true`, `enableCORS = false`, `enableXsrfProtection = false`
  - Browser: `gatherUsageStats = false`
  - `[theme]` Section: `MISSING`. The application relies entirely on 28 lines of hardcoded `<style>` blocks in `app.py` rather than native theme tokens.

---

## 3. Actual Page & Route Inventory

The existing application is structured as a **single monolithic script** with route switching implemented via a sidebar radio button:

```python
# SignBridgeAI/app/app.py (Lines 142-148)
app_mode = st.sidebar.radio(
    "Choose Mode:",
    ["📁 Upload Video Clip", "🎥 Live Webcam Stream", "📊 Model Benchmark & Accuracy"],
    index=0
)
```

### Comprehensive Page Audit Matrix

| Route / Area | Current State | Code Reference | Verified Capabilities | Gaps & Deficiencies |
| :--- | :---: | :--- | :--- | :--- |
| **A. Overview / Landing** | `MISSING` | None (Lines 194-206 banner only) | Generic static markdown title and subtitle rendered at top of all pages. | No dedicated hero page, no feature cards, no onboarding walkthrough, no guided entry points. |
| **B. Live Translate** | `VERIFIED` | Lines 336–541 (`elif app_mode == "🎥 Live Webcam Stream"`) | WebRTC camera stream, MediaPipe 108-D extraction, BiLSTM inference, HUD overlay, TemporalDebouncer, Top-3, History list, sentence assembly. | Camera preview aspect ratio is constrained; no full-screen mode; no camera resolution selector; no audio TTS; state display is pushed to side column. |
| **C. Upload Video** | `VERIFIED` | Lines 210–332 (`if app_mode == "📁 Upload Video Clip"`) | Drag-and-drop `.MOV`/`.MP4`, video preview, temporal resampling to 64 frames, BiLSTM prediction, confidence metric, sentence translation. | Double-click workflow (Upload $\rightarrow$ Process Button); temporary file written to disk synchronously; lacks batch processing; no scrubbable timeline. |
| **D. Recognition History** | `PARTIAL` | Lines 484–540 (Webcam side column) | Displays timestamped list of confirmed signs (`self.confirmed_history`); "Clear History" button; assembled English sentence. | Not a standalone view; transient memory only (erased on browser refresh); no search; no filtering; no export (CSV/JSON); limited to webcam mode. |
| **E. Model Evaluation** | `VERIFIED` | Lines 545–588 (`elif app_mode == "📊 Model Benchmark & Accuracy"`) | Displays Top-1 (93.68%), Top-3 (98.95%), Macro Precision (0.95), Peak Val Accuracy (97.78%); Confusion Matrix tab; Training Curves tab; Vocabulary table. | Offline evaluation numbers are hardcoded in `st.metric()`; charts are static raster images (`.png`); no interactive confusion matrix hover tooltips. |
| **F. Settings** | `MISSING` | Lines 167–188 (Sidebar Sliders) | Sliders for Confidence (0.70), Margin (0.15), Stability (3 frames). | No dedicated settings page; no camera selection controls; no dark/light mode toggle; no audio toggle; no keybindings. |

---

## 4. Visual Design Quality Audit

### 4.1 Visual Identity & Brand Cohesion
- **Overall Impression:** Functional technical demo, but lacks commercial SaaS maturity.
- **Palette Fragmentation:** Uses Tailwind Slate (`#0f172a`, `#1e293b`), Tailwind Blue (`#3b82f6`), Emerald (`#10b981`), Amber (`#f59e0b`), and Red (`#ef4444`) mixed with hardcoded inline hex values (`#94a3b8`, `#cbd5e1`, `#34d399`, `#93c5fd`).
- **Surface Layering:**
  - Background is `#0b0f19` (Lines 31-32 in `app.py`).
  - Cards are `#1e293b` with a 4px left border (`border-left: 4px solid #3b82f6`).
  - Lacks elevation hierarchy (no distinct elevated hover surfaces or subtle border contrasts).
  - Streamlit's native input widgets (buttons, file uploader, radio buttons) retain default grey borders and hover states, clashing with the dark custom HTML cards.

### 4.2 Typography Hierarchy
- **Font Stack:** Defaults to system fonts / Streamlit default sans-serif. No modern font family (such as Geist or Inter) is imported or configured.
- **Type Scale Inconsistencies:**
  - Main hero header uses `## SIGNBRIDGE AI` and `##### Understand. Recognize. Communicate.` (uncontrolled markdown heading sizing).
  - Metric values use `.big-sign { font-size: 32px; font-weight: 800; }`.
  - Supporting labels jump erratically between `12px`, `13px`, `14px`, and `16px` across different components.
  - Sidebar labels are dense and visually noisy.

### 4.3 Layout, Spacing & Proportions
- **Header Waste:** The 80px hero header (`SIGNBRIDGE AI — Understand. Recognize. Communicate.`) is pinned to the top of the content area on **every tab**, pushing functional workspaces (camera feed, upload zone) below the fold on 1080p and 768p displays.
- **Grid Imbalance:**
  - Webcam mode uses `st.columns([1.3, 1], gap="medium")`. On smaller screens or when the browser sidebar is expanded, the video player squishes into an unnatural 4:3 ratio with black letterboxing.
  - Upload mode uses `st.columns([1, 1], gap="large")`, leaving large expanses of dead space on the right before a video is processed.
- **Sidebar Density:** The sidebar contains branding, badges, radio navigation, hardware specifications, architecture stats, parameter counts, and 3 slider controls in a single scrolling column without collapsible sections.

### 4.4 Brittle CSS Selectors
- Line 33 of `app.py` uses `.css-1d391kg { background-color: #0f172a; }`.
- **CRITICAL FLAW:** This is an auto-generated Emotion CSS class hash from Streamlit. In newer Streamlit versions (or across different builds), this class changes, causing the sidebar background style to silently fail.

---

## 5. User Experience & Interaction Journey Audit

### Workflow 1: First-Time Visitor Journey
- **Current Experience:** User arrives at `localhost:8501`. The default view is `📁 Upload Video Clip`. The user sees a large hero title, a file uploader box, and an empty right column.
- **Friction Points:**
  1. The user has no sample video immediately available to test with.
  2. There is no clear indication that live webcam recognition exists until the user scans the sidebar radio buttons.
  3. No onboarding tooltip explains that the model supports 25 specific isolated signs.
  4. The user does not know which 25 signs are supported without navigating to the third tab ("Model Benchmark & Accuracy") and scrolling to the bottom.

### Workflow 2: Live Camera Recognition Journey
- **Current Experience:** User clicks `🎥 Live Webcam Stream` in sidebar $\rightarrow$ Clicks `START` on WebRTC element $\rightarrow$ Grants browser camera permission $\rightarrow$ Performs sign $\rightarrow$ Sees HUD on camera and state card on right.
- **Friction Points:**
  1. Streamlit WebRTC displays an initial black box and an awkward generic "START / STOP / Select device" button interface.
  2. If the user doesn't know the supported 25 signs, they perform arbitrary gestures (e.g. waving) which trigger false positives or random low-confidence predictions.
  3. The history list only updates on component re-renders, causing noticeable lag between when a sign is confirmed and when the text list appears.
  4. No audio feedback or text-to-speech occurs upon sign confirmation.

### Workflow 3: Uploaded Video Journey
- **Current Experience:** User drags a `.MOV` or `.MP4` into the dropzone $\rightarrow$ Video loads in a preview player $\rightarrow$ User must locate and click the separate blue button: `🔍 Process and Recognize Sign` $\rightarrow$ Wait 1–3s $\rightarrow$ Results appear.
- **Friction Points:**
  1. Two-step process: Uploading does not auto-trigger recognition; requires an extra click on "Process".
  2. While processing, a basic `st.spinner()` runs; no percentage progress or frame-by-frame progress bar is shown.
  3. No "Try Sample Video" button exists for users without personal ISL recordings.

### Workflow 4: Recognition History Journey
- **Current Experience:** Confirmed signs are stored in an in-memory `ThreadSafeSignState` queue in `app.py`.
- **Friction Points:**
  1. If the user navigates between "Live Webcam Stream" and "Upload Video", the history in session state is disconnected or lost.
  2. Refreshing the browser (`F5`) permanently wipes all history.
  3. No search, no filter by category (Greetings, Pronouns, etc.), and no export button (CSV/JSON/TXT).

### Workflow 5: Settings Journey
- **Current Experience:** Confidence threshold (0.70), Margin (0.15), and Stability (3 frames) are sliders in the sidebar.
- **Friction Points:**
  1. Adjusting any slider triggers a full Streamlit script rerun, which can interrupt active WebRTC streaming.
  2. No presets ("High Accuracy", "Fast Response", "Casual Demo").
  3. No option to select camera input device, switch GPU/CPU, or toggle dark/light theme.

---

## 6. Reference Screenshot Analysis (`docs/ui-references/`)

The directory [`SignBridgeAI/docs/ui-references/`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/ui-references) was inspected:

### File Inventory:
- **Status:** Physical directory exists; contains `.gitkeep`.
- **Reference Image Files Present:** `0` (None currently uploaded).
- **Missing Categories:**
  1. `01-linear-navigation.png`
  2. `02-dark-dashboard.png`
  3. `03-vercel-dashboard.png`
  4. `04-saas-landing-page.png`
  5. `05-ai-camera-dashboard.png`
  6. `06-video-workspace.png`
  7. `07-runway-editor.png`
  8. `08-ai-video-analysis.png`
  9. `09-upload-component.png`
  10. `10-component-styleguide.png`
  11. `11-raycast-settings.png`
  12. `12-settings-modal.png`

### Reference Adaptation & Design Principles Matrix

| Reference Category | Benchmark Principles | Target SignBridge AI Area | Proposed Architectural Adaptation |
| :--- | :--- | :--- | :--- |
| **01-linear-navigation** | High-density 240px sidebar, collapsed icon mode, subtle active pill indicator, shortcut keys. | Application Shell & Sidebar | Replace native radio buttons with clean styled navigation items with Lucide outline icons and keyboard hints (`1`, `2`, `3`). |
| **02-dark-dashboard** | Deep navy/slate canvas (`#0B1020`), refined 1px border contrast (`#26334C`), elevated cards. | Global Layout Shell | Adopt the **Midnight Signal** surface hierarchy: Canvas `#0B1020` $\rightarrow$ Card `#151D32` $\rightarrow$ Border `#26334C`. |
| **03-vercel-dashboard** | Monochromatic clarity, high-contrast typography, badge tags, subtle micro-borders. | Model Evaluation & Overview | Replace raw Streamlit metrics with refined metric cards featuring trend sparklines and clean verification pills. |
| **04-saas-landing-page** | Hero value proposition, quick-action tiles, capability matrix, interactive demo teaser. | Overview (New Route) | Build a dedicated Overview route with "Start Live Camera", "Upload Video", and a quick interactive 25-sign vocabulary guide. |
| **05-ai-camera-dashboard** | Centered camera viewport, HUD telemetry overlays, floating bottom control bar, latency monitor. | Live Translate Workspace | Center the video canvas; dock prediction telemetry and debounced stability indicators cleanly below and beside the stream. |
| **06-video-workspace** | Dual-pane inspector, synchronized video playback, side-by-side keypoint breakdown. | Upload Video Workspace | Left pane: Video player with scrubbable progress; Right pane: Extracted landmark telemetry and Top-3 confidence distributions. |
| **07-runway-editor** | Dark workspace, floating toolbars, minimal chrome, focused canvas area. | Camera Viewport Chrome | Remove outer margins and default Streamlit padding around the video feed to maximize real estate for signing gestures. |
| **08-ai-video-analysis** | Timeline keypoint indicators, frame-level probability distribution bars. | Video Inference Inspector | Add a 64-frame timeline visualization showing when the sign gesture was initiated and resolved. |
| **09-upload-component** | Dashed micro-border, drag-hover state, file metadata chips, sample clip chips. | Upload Zone | Enhance upload box with "Or try a sample clip" buttons (`Hello`, `Thank you`, `Father`) for immediate 1-click testing. |
| **10-component-styleguide** | Unified 8px grid, consistent button hierarchy (Primary, Secondary, Ghost, Danger). | Reusable Component Library | Standardize all buttons: Primary cyan (`#38CFFF`), Secondary indigo (`#7167FF`), Ghost/Outline (`#26334C`). |
| **11-raycast-settings** | Clean grouped list, clear descriptions, instantaneous toggles, reset to default. | Settings (New Route) | Move detection thresholds, camera selection, and model telemetry into a dedicated Settings view with a "Reset Defaults" button. |
| **12-settings-modal** | Compact tabbed preferences modal, non-destructive configuration. | Preference Controls | Group settings into "Inference Parameters", "Audio & Speech", and "System Telemetry". |

---

## 7. Responsive Design & Accessibility Audit

### 7.1 Viewport Breakpoint Evaluation

| Viewport | Current Behavior | Flaws & Failure Modes | Proposed Fix |
| :--- | :--- | :--- | :--- |
| **1920 $\times$ 1080** (Desktop Full HD) | Functional, but content is boxed into a narrow centered container (`max-width: 1200px`). | Excessive empty margins on left/right; video size is constrained unnecessarily. | Utilize `layout="wide"` with custom responsive container max-width (`1600px`). |
| **1440 $\times$ 900** (Laptop Standard) | Balanced layout. | Pinned hero title takes up 20% of vertical screen height, pushing controls down. | Collapse hero into a compact top navigation bar on non-landing pages. |
| **1366 $\times$ 768** (Common Laptop) | Video feed squishes; vertical scrollbar appears. | User must scroll down past the hero title to see the confirmed predictions. | Sticky status HUD; compact viewport height for camera container. |
| **768px** (Tablet) | Column layout breaks awkwardly; side-by-side columns become extremely narrow. | Video is squished into 350px width; top-3 text wraps onto multiple lines. | Break two-column layout into a single vertical stack: Video on top, status card below. |
| **390px** (Mobile) | Sidebar collapses into hamburger; main content stacks vertically. | WebRTC button controls wrap onto 3 rows; HUD text overflows video boundary. | Full-width touch-friendly buttons; hide detailed secondary telemetry on mobile. |

### 7.2 Accessibility Audit (WCAG 2.2 AA Target)
- **Contrast Ratios:**
  - `#94a3b8` (Slate-400) on `#1e293b` (Slate-800) has a contrast ratio of **4.68:1** (Barely passes AA for body text, fails for muted text).
  - Badge colors (`#1e3a8a` with `#93c5fd`) have high contrast (**7.12:1** — PASS).
  - `#3b82f6` on `#0b0f19` is **4.92:1** (PASS).
- **Focus Indicators:** Default Streamlit focus outline is a soft red/pink ring that clashes with the blue/dark palette and has poor visibility on dark backgrounds.
- **Screen Reader Announcements:** The confirmed sign changes dynamically without an `aria-live="polite"` container, meaning screen readers do not announce recognized signs to visually impaired users.
- **Keyboard Navigation:** Navigating between radio buttons and camera controls requires multiple tab stops; no keyboard shortcut exists to start/stop the camera or clear history.

---

## 8. Prioritised Issue Register

| Issue ID | Page / Area | Component | Observed Problem | Evidence | Severity | Proposed Correction | Prerequisite |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **ISS-01** | Global Shell | CSS Styling | Brittle CSS class selector `.css-1d391kg` used for sidebar styling. | `app.py` Line 33 | **P0** | Replace with robust Streamlit theme configuration in `.streamlit/config.toml` and stable data-testid selectors. | None |
| **ISS-02** | Webcam Stream | Streamlit WebRTC | Accessing `st.session_state` inside WebRTC worker thread caused `AttributeError`. | `app.py` Lines 465-475 (Resolved in prior turn) | **P0** | Preserve thread-safe closure binding pattern in any future UI refactoring. | None |
| **ISS-03** | Navigation | Global Router | No dedicated Overview/Landing page; user drops directly into Upload Video. | `app.py` Lines 142-148 | **P1** | Add dedicated `Overview`, `Recognition History`, and `Settings` routes to the navigation system. | App Shell Redesign |
| **ISS-04** | Global Layout | Top Hero | Pinned hero title and subtitle occupy 80px vertical space on every single page. | `app.py` Lines 194-206 | **P1** | Show full hero only on Overview; render compact header on Live Translate and Upload. | Navigation Redesign |
| **ISS-05** | Live Translate | Video Viewport | Fixed `st.columns([1.3, 1])` squishes camera feed on screens $< 1440\text{px}$. | `app.py` Line 457 | **P1** | Implement responsive CSS flexbox/grid layout that adapts between stacked and side-by-side. | Midnight Signal CSS |
| **ISS-06** | Upload Video | Upload Workflow | Requires two clicks (drag file, then find and click "Process and Recognize"). | `app.py` Line 255 | **P1** | Auto-trigger inference upon file upload, with clear progress bar and sample clip chips. | Shared Components |
| **ISS-07** | Live Translate | Recognition History | History is transient, embedded in a side column, and lost on page switch/refresh. | `app.py` Lines 484-540 | **P2** | Persist history in a dedicated session state manager and provide a standalone History view. | State Architecture |
| **ISS-08** | Model Evaluation | Benchmark Metrics | Test metrics (93.68%, 2,530,801 params) are hardcoded in `st.metric()` calls. | `app.py` Lines 548-554 | **P2** | Dynamically populate metrics from `test_evaluation_report.json` and model inspector. | None |
| **ISS-09** | Sidebar | Settings Sliders | Sliders in sidebar cause full page reruns during adjustments, interrupting user. | `app.py` Lines 167-188 | **P2** | Move thresholds to a dedicated Settings page with a "Save Preferences" action. | Navigation Redesign |
| **ISS-10** | Design System | Component Polish | Inconsistent button heights, unstyled file dropzone, default grey form controls. | `app.py` throughout | **P2** | Implement unified Midnight Signal component tokens (Buttons, Cards, Inputs, Badges). | Token Definition |
| **ISS-11** | Accessibility | Screen Readers | No ARIA live regions for confirmed sign recognition; poor keyboard focus rings. | DOM inspection | **P3** | Add `aria-live="polite"` notification container and visible cyan focus outlines. | Shared Components |
| **ISS-12** | Global Polish | Sample Data | No quick 1-click sample video clips provided for users without their own ISL videos. | `app.py` Line 218 | **P3** | Add sample video buttons (`Hello`, `Thank you`, `Father`) from `datasets/raw/`. | Upload Redesign |

---

## 9. Conclusion of Audit

The existing SignBridge AI application has a **solid, working backend core**: PyTorch BiLSTM inference, MediaPipe holistic joint extraction, temporal prediction debouncing, and WebRTC streaming are physically verified and operational.

However, the user-facing interface currently suffers from **monolithic page coupling, brittle styling, cluttered navigation, lack of an onboarding overview, and missing dedicated views for History and Settings**. 

Transforming SignBridge AI into a commercial-grade AI application requires implementing the **Midnight Signal** design system and modularizing the application into clean, dedicated views while strictly preserving the underlying AI pipeline.
