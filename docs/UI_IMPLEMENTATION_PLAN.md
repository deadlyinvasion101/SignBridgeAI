# SignBridge AI — Master UI/UX Implementation Plan & Architecture Blueprint

**Document Version:** 1.0.0  
**Blueprint Date:** November 2026  
**Project:** SignBridge AI — Indian Sign Language Translation System  
**Design Theme:** **MIDNIGHT SIGNAL**  
**Engineering Runtime:** Streamlit 1.67.0 | streamlit-webrtc 0.79.1 | PyTorch 2.6.0+cu124 | NVIDIA RTX 4050 Laptop GPU  

---

## 1. Official Visual Identity: "Midnight Signal"

### 1.1 Brand Personality & Aesthetic Philosophy
SignBridge AI's visual identity bridges high-performance computer vision with human-centric accessibility. The aesthetic blends:
- **Linear's** information density and micro-border elegance.
- **Vercel's** monochrome typography hierarchy and crisp dashboard layout.
- **Supabase's** deep developer-grade dark surfaces and purposeful neon accents.
- **Runway's** distraction-free media canvas composition.

The design avoids decorative clutter, excessive glow, or non-functional gradients. Every pixel, badge, and border serves an explicit informational purpose.

### 1.2 Official Color Tokens

```css
/* SignBridge AI — Midnight Signal Official Design Tokens */
:root {
  /* Surfaces */
  --sb-canvas: #0B1020;            /* Main background canvas */
  --sb-sidebar: #0A0F1C;           /* Navigation sidebar */
  --sb-surface-primary: #151D32;   /* Standard card & container surface */
  --sb-surface-elevated: #1B2740;  /* Hovered cards, dropdowns, popovers */
  --sb-border-subtle: #1E293B;     /* Inner dividers and inactive lines */
  --sb-border-standard: #26334C;   /* Standard 1px component borders */
  --sb-border-focus: #38CFFF;      /* Active selection & focus outlines */

  /* Brand Accents */
  --sb-cyan-primary: #38CFFF;      /* Primary action, active tab, key stats */
  --sb-indigo-secondary: #7167FF;  /* Secondary actions, category badges */
  
  /* Semantic Status Indicators */
  --sb-status-success: #45D6A0;    /* Confirmed sign, verified model metrics */
  --sb-status-warning: #F5B94C;    /* Held/stabilizing gesture, provisional state */
  --sb-status-error: #FF647C;      /* Corrupt video, dropped frames, alerts */

  /* Typography */
  --sb-text-primary: #F5F7FC;      /* Headings, confirmed sign text, metrics */
  --sb-text-secondary: #9BAAC2;    /* Navigation items, subtitles, table text */
  --sb-text-muted: #75839A;        /* Micro-labels, timestamps, metadata */
}
```

### 1.3 Typography Scale & Hierarchy

The application will target **Geist** or **Inter** as primary font families with a clean system sans-serif fallback stack (`system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`).

| Hierarchy Level | Font Size | Font Weight | Line Height | Tracking | Token Role | Example Usage |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Hero Heading** | 36px | 800 (Extrabold) | 1.15 | -0.02em | `--sb-text-primary` | "SignBridge AI" on Overview |
| **Page Title** | 24px | 700 (Bold) | 1.25 | -0.01em | `--sb-text-primary` | "Live Camera Recognition" |
| **Section Heading** | 18px | 600 (Semibold) | 1.35 | 0.00em | `--sb-text-primary` | "Live Camera Feed", "Candidate Predictions" |
| **Card Title** | 15px | 600 (Semibold) | 1.40 | 0.00em | `--sb-text-secondary` | "Debounced Recognition State" |
| **Confirmed Sign** | 32px | 800 (Extrabold) | 1.10 | 0.02em | `--sb-cyan-primary` | "**HELLO**", "**FATHER**" |
| **Body Text** | 14px | 400 (Regular) | 1.50 | 0.00em | `--sb-text-secondary` | Descriptions, instructions, guides |
| **Supporting Text** | 13px | 400 (Regular) | 1.45 | 0.00em | `--sb-text-muted` | Device status, camera resolution |
| **Micro Labels** | 11px | 600 (Semibold) | 1.30 | 0.05em | `--sb-text-muted` | Badges, column headers, timestamps |
| **Numeric Metrics** | 22px | 700 (Bold) | 1.20 | -0.01em | `--sb-text-primary` | "93.68%", "25 FPS", "2,530,801" |

---

## 2. Target Information Architecture & Page Structure

Instead of cramming functionality into 3 arbitrary tabs or relying on a crowded sidebar, the redesigned application will feature **6 dedicated, logically segregated workspaces**:

```mermaid
flowchart TD
    Shell["Application Shell & Navigation (Midnight Signal)"]
    
    Shell --> P1["1. Overview / Landing"]
    Shell --> P2["2. Live Translate"]
    Shell --> P3["3. Upload Video"]
    Shell --> P4["4. Recognition History"]
    Shell --> P5["5. Model Evaluation"]
    Shell --> P6["6. Settings & Preferences"]

    P1 --> P1_A["Hero Brand Statement"]
    P1 --> P1_B["Quick Action Launchers"]
    P1 --> P1_C["Verified Model Telemetry"]
    P1 --> P1_D["Interactive 25-Sign Guide"]

    P2 --> P2_A["Maximized Video Canvas"]
    P2 --> P2_B["Real-Time HUD Telemetry"]
    P2 --> P2_C["Debounced Stability Meter"]
    P2 --> P2_D["Live Gloss Sentence Builder"]

    P3 --> P3_A["Modern Drag-and-Drop Zone"]
    P3 --> P3_B["1-Click Sample Video Chips"]
    P3 --> P3_C["Synchronized Video Player"]
    P3 --> P3_D["Inference & Landmark Inspector"]

    P4 --> P4_A["Persistent Session Log Table"]
    P4 --> P4_B["Category Filter & Search"]
    P4 --> P4_C["Export (CSV / JSON / TXT)"]
    P4 --> P4_D["Sentence Translation History"]

    P5 --> P5_A["Held-Out Benchmark Metric Cards"]
    P5 --> P5_B["Confusion Matrix Inspector"]
    P5 --> P5_C["Training Convergence Curves"]
    P5 --> P5_D["25-Class Per-Sign Performance"]

    P6 --> P6_A["Detection Sensitivity Presets"]
    P6 --> P6_B["Camera Device Preferences"]
    P6 --> P6_C["Audio / Speech Output Controls"]
    P6 --> P6_D["Reset to System Defaults"]
```

### Detailed Functional Specification per Route:

### 2.1 Route 1: Overview
- **Header:** Clean branded identity with verified status badge: `● AI ENGINE READY (RTX 4050 GPU)`.
- **Value Proposition Card:** Concise explanation of ISL isolated sign perception and temporal neural attention.
- **Primary CTAs:**
  - `[📹 Start Live Webcam Translation]` $\rightarrow$ routes directly to Live Translate.
  - `[📁 Upload Sign Video Clip]` $\rightarrow$ routes directly to Upload Video.
- **Model Status Snapshot:** Displays 25 classes supported, 2.53M BiLSTM parameters, and 93.68% offline held-out accuracy.
- **Interactive Vocabulary Guide:** Searchable chip list of the 25 supported ISL words grouped by category (Greetings, Pronouns, People, Adjectives, Places, Jobs). Clicking a word displays its expected signing cues.

### 2.2 Route 2: Live Translate (Primary Workspace)
- **Video Canvas:** Prominently positioned with clean 1px border (`#26334C`) and subtle active glow (`#38CFFF`) when streaming.
- **Stream Controls:** Unified start/stop camera bar with live camera device selector.
- **Live Recognition Card:**
  - Active Sign state badge (`CONFIRMED` in emerald, `STABILIZING` in amber, `IDLE` in muted).
  - Prominent confirmed sign typography (`32px` bold cyan).
  - Real-time confidence progress bar ($0 - 100\%$).
  - Top-3 candidate probability distribution breakdown.
- **Real-Time Sentence Assembly:** Displays the running sequence of unique recognized signs translated into a natural English sentence via `SentenceAssembler`.

### 2.3 Route 3: Upload Video
- **Dropzone:** Minimalist dashed border dropzone supporting drag-and-drop of `.MOV` and `.MP4` files.
- **Sample Clips Carousel:** 4 instant one-click sample buttons loaded from `datasets/raw/` (`Hello`, `Thank you`, `Father`, `Happy`) so first-time visitors can test instantly without supplying videos.
- **Synchronized Dual-View:** Left pane: HTML5 video player; Right pane: Extracted landmark telemetry and model classification rankings.

### 2.4 Route 4: Recognition History
- **Persistent Data Table:** Clean, searchable log of all confirmed signs during the user's session.
- **Columns:** Timestamp (`HH:MM:SS`), Recognized Sign, Category, Confidence Score, English Sentence context.
- **Controls:** Category filter dropdown, search bar, `[Clear Log]` button, and `[Export CSV]` / `[Export JSON]` buttons.

### 2.5 Route 5: Model Evaluation
- **Benchmark Header:** Explicit disclaimer distinguishing offline test set evaluation (95 held-out videos) from live real-world webcam inference.
- **Metric Tiles:** Top-1 Accuracy (93.68%), Top-3 Accuracy (98.95%), Macro Precision (0.95), Peak Validation Accuracy (97.78%).
- **Visual Artifacts:** Tabbed display for the Confusion Matrix (`logs/confusion_matrix.png`) and Training Curves (`logs/training_curves.png`).
- **Class Benchmark Table:** Full 25-class table with per-class sample counts and precision metrics loaded from `logs/test_evaluation_report.json`.

### 2.6 Route 6: Settings & Preferences
- **Inference Tuning Presets:**
  - `High Precision` (Confidence: 0.85, Margin: 0.25, Stability: 4 frames)
  - `Balanced` (Default: Confidence: 0.70, Margin: 0.15, Stability: 3 frames)
  - `Fast Demo` (Confidence: 0.55, Margin: 0.10, Stability: 2 frames)
- **Manual Threshold Sliders:** Fine-tune confidence, margin, and stability count.
- **Audio & Speech (Future Extension):** Toggle for Web Speech API text-to-speech voice output upon confirmed sign recognition.
- **Reset Button:** `[Reset All Settings to Factory Default]`.

---

## 3. Shared Design System & Component Architecture

To eliminate scattered inline HTML, brittle CSS hacks, and redundant code, the frontend will be refactored into a **modular component hierarchy** under `SignBridgeAI/app/`:

```text
SignBridgeAI/app/
├── app.py                      <-- Master router and clean application controller
├── styles/
│   └── midnight_signal.css     <-- Centralized Midnight Signal stylesheet
├── components/
│   ├── __init__.py
│   ├── shell.py                <-- Sidebar, navigation header, status chips
│   ├── cards.py                <-- MetricCard, PredictionCard, StateCard, TelemetryCard
│   ├── buttons.py              <-- Button variants (Primary, Secondary, Ghost, Danger)
│   ├── inputs.py               <-- Custom dropzone, search bar, sliders
│   └── feedback.py             <-- Alerts, empty states, toasts, loading skeleton
└── state/
    ├── __init__.py
    └── session.py              <-- Centralized, thread-safe session state manager
```

### Component Responsibilities:

| Component | Responsibility | Inputs | Outputs |
| :--- | :--- | :--- | :--- |
| `render_app_shell(current_route)` | Renders 240px Midnight Signal sidebar, navigation items, brand badges, and active route state. | `current_route: str` | `selected_route: str` |
| `render_header(title, subtitle, badge)` | Renders compact, standardized page header with optional status badge. | `title, subtitle, badge` | HTML DOM element |
| `render_prediction_card(state)` | Displays confirmed sign, confidence meter, provisional state, and Top-3 ranking. | `DebouncerState` | Interactive HTML Card |
| `render_metric_card(label, val, delta)` | High-density Vercel-style metric tile for benchmark scores and hardware telemetry. | `label, value, delta, sub` | Interactive HTML Card |
| `render_video_dropzone()` | Drag-and-drop container with sample video chips and upload progress. | None | `uploaded_file or None` |
| `render_history_table(history)` | Searchable, filterable data table for confirmed signs with export actions. | `List[HistoryEntry]` | Filtered table & CSV download |
| `render_empty_state(icon, title, desc)` | Consistent placeholder shown when video, camera, or history is empty. | `icon, title, desc` | HTML DOM element |

---

## 4. Reference Screenshot Mapping Table

| Reference Category | Benchmark Principle | Target SignBridge AI Area | Concrete Implementation Adaptation |
| :--- | :--- | :--- | :--- |
| **01-linear-navigation** | High-density 240px sidebar, active pill background, keyboard shortcuts. | Navigation Sidebar (`shell.py`) | Vertical navigation list with active cyan pill indicator (`#1B2740` with 2px cyan left-border) and badge chips. |
| **02-dark-dashboard** | Deep canvas contrast, crisp 1px borders, subtle surface elevations. | Global App Canvas (`midnight_signal.css`) | Canvas `#0B1020`, Cards `#151D32`, Borders `#26334C`, Hover `#1B2740`. |
| **03-vercel-dashboard** | High-contrast typography, monochrome metrics, small pill badges. | Model Evaluation (`pages/evaluation.py`) | Metric tiles with bold primary figures (`#F5F7FC`) and secondary muted context (`#75839A`). |
| **04-saas-landing-page** | Hero statement, quick launcher cards, feature matrix. | Overview (`pages/overview.py`) | Hero banner with immediate launch cards for Live Translate and Upload Video. |
| **05-ai-camera-dashboard** | Centered camera viewport, real-time telemetry HUD overlay, status badge. | Live Translate (`pages/webcam.py`) | Prominent 16:9 centered video feed with docked debouncer status badge directly beside it. |
| **06-video-workspace** | Side-by-side synchronized player and telemetry inspector. | Upload Video (`pages/upload.py`) | Split layout: 55% left video preview, 45% right prediction telemetry and confidence chart. |
| **07-runway-editor** | Dark workspace, clean toolbars, distraction-free media focus. | Camera Canvas Container | Remove default Streamlit whitespace surrounding the video stream. |
| **08-ai-video-analysis** | Timeline keypoint visualization and temporal probability curves. | Video Analysis Telemetry | Display 64-frame resampled temporal bar chart showing prediction evolution over time. |
| **09-upload-component** | Dashed micro-borders, drag hover transitions, sample file chips. | Upload Dropzone (`inputs.py`) | Dashed `#26334C` border transitioning to `#38CFFF` on hover; sample clip buttons. |
| **10-component-styleguide** | 4px/8px spatial rhythm, unified button hierarchy. | Reusable Buttons (`buttons.py`) | Primary cyan (`#38CFFF`), Secondary indigo (`#7167FF`), Ghost outline (`#26334C`). |
| **11-raycast-settings** | Grouped preference rows, segmented controls, instant reset. | Settings (`pages/settings.py`) | Grouped sections for "Detection Thresholds", "Camera Source", and "Speech Output". |
| **12-settings-modal** | Non-destructive preferences, clean segmented tabs. | Settings Tab Groups | Segmented settings views without triggering full Streamlit reruns until saved. |

---

## 5. Responsive Design & Accessibility Implementation Strategy

### 5.1 Breakpoint Adaptation Rules

```css
/* Responsive Layout Containers */
.sb-workspace-container {
  display: grid;
  grid-template-columns: 1.3fr 1fr;
  gap: 20px;
}

/* Tablet & Smaller Screens */
@media (max-width: 1024px) {
  .sb-workspace-container {
    grid-template-columns: 1fr;  /* Stack camera on top, telemetry below */
    gap: 16px;
  }
}

/* Mobile Screens */
@media (max-width: 640px) {
  .sb-metric-grid {
    grid-template-columns: 1fr;
  }
  .sb-big-sign {
    font-size: 24px;
  }
}
```

### 5.2 Accessibility Enhancements (WCAG 2.2 AA)
1. **Contrast Compliance:** All text tokens adhere to minimum **4.5:1** contrast on `#151D32` surface backgrounds (Primary text `#F5F7FC` achieves **14.2:1**; Secondary text `#9BAAC2` achieves **6.8:1**).
2. **Keyboard Accessibility:** Streamlit buttons and inputs maintain a visible **2px solid `#38CFFF`** focus ring on `:focus-visible`.
3. **Screen Reader Live Regions:** Confirmed signs are rendered inside an HTML container with `role="status"` and `aria-live="polite"` so screen readers announce newly recognized signs automatically.
4. **Non-Color Indicators:** All status indicators pair color with text and icon glyphs (e.g. `🟢 Confirmed`, `🟡 Stabilizing`, `⚪ Idle`).

---

## 6. Technical Constraints & Preservation Guardrails

To prevent any regressions in the existing working recognition engine:

1. **Streamlit Native Theme Configuration:**
   - Configure [`SignBridgeAI/.streamlit/config.toml`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/.streamlit/config.toml) with native `[theme]` settings to establish the dark base without relying on fragile class hash selectors.
2. **WebRTC Background Thread Safety:**
   - Video streaming callbacks in `streamlit-webrtc` execute in an asynchronous background worker thread.
   - **MANDATORY RULE:** Never access `st.session_state` inside `video_processor_factory` or `SignVideoProcessor.recv()`. State sharing must always use the verified `ThreadSafeSignState` reference captured on the main thread.
3. **Model & Checkpoint Immobility:**
   - [`bilstm_best.pt`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/checkpoints/bilstm_best.pt) and [`best.pt`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/checkpoints/best.pt) must remain untouched.
   - Input tensor shape $(1, 64, 108)$ and 25-class vocabulary mapping must remain identical across all UI views.
4. **No New Heavy Frontend Dependencies:**
   - Zero external frontend frameworks (no React/Next.js migration).
   - Motion libraries (GSAP, Vanta, Lenis) remain excluded until core usability and layout are verified.

---

## 7. Sequential Implementation Roadmap

The redesign will proceed across **14 distinct, structured phases**:

```text
Phase 1:  Audit Approval & Baseline Freezing (COMPLETED in this task)
Phase 2:  Native Streamlit Theme Configuration & Midnight Signal CSS Tokens
Phase 3:  Reusable Component Library (Shell, Cards, Buttons, Inputs, Feedback)
Phase 4:  Session State & Router Architecture (6 Clean Routes)
Phase 5:  Overview & Landing Page Implementation
Phase 6:  Live Translate Workspace Redesign (Camera Canvas, Telemetry Dock)
Phase 7:  Upload Video Workspace Redesign (Dropzone, Sample Clips, Dual View)
Phase 8:  Recognition History Implementation (Table, Filters, CSV/JSON Export)
Phase 9:  Model Evaluation Dashboard (Dynamic Report Parser, Confusion Matrix)
Phase 10: Settings & Preferences Page (Threshold Presets, Audio Toggle)
Phase 11: Micro-Interactions, Keyboard Shortcuts & Focus States
Phase 12: Responsive Breakpoint Verification (1080p, 1440p, Tablet, Mobile)
Phase 13: Accessibility Testing & Screen Reader Validation
Phase 14: End-to-End Visual QA & Performance Verification
```

### Safe Parallel Workstreams vs Sequential Prerequisite Chains

```mermaid
graph TD
    P2["Phase 2: Theme & CSS Tokens"] --> P3["Phase 3: Component Library"]
    P3 --> P4["Phase 4: Router & State Shell"]
    
    P4 --> P5["Phase 5: Overview Page"]
    P4 --> P6["Phase 6: Live Translate Workspace"]
    P4 --> P7["Phase 7: Upload Video Workspace"]
    P4 --> P8["Phase 8: Recognition History"]
    P4 --> P9["Phase 9: Model Evaluation"]
    P4 --> P10["Phase 10: Settings Workspace"]

    P5 & P6 & P7 & P8 & P9 & P10 --> P11["Phase 11: Interactions & Shortcuts"]
    P11 --> P12["Phase 12: Responsive Optimization"]
    P12 --> P13["Phase 13: Accessibility Audit"]
    P13 --> P14["Phase 14: Final Visual QA"]
```

- **Sequential Prerequisite:** Phases 2, 3, and 4 MUST be completed sequentially before individual pages are redesigned.
- **Safe Parallel Workstreams:** Once Phase 4 is established, Phases 5, 7, 8, 9, and 10 can be developed in parallel without touching the WebRTC video streaming code in Phase 6.

---

## 8. Acceptance Criteria for Each Phase

| Phase | Deliverable | Acceptance Criteria |
| :---: | :--- | :--- |
| **Phase 2** | `config.toml` & `midnight_signal.css` | Native Streamlit theme matches `#0B1020` canvas; CSS variables load without `.css-*` hash selectors. |
| **Phase 3** | `components/` modules | `render_metric_card`, `render_prediction_card`, and buttons render cleanly in isolation. |
| **Phase 4** | `shell.py` & Navigation Router | Switching between 6 routes preserves `st.session_state` without memory leaks or crashes. |
| **Phase 5** | Overview Page | First-time visitor sees value proposition, 25-sign chip guide, and 1-click launch buttons. |
| **Phase 6** | Live Translate Page | Camera feed displays at 16:9 ratio; HUD renders cleanly; zero WebRTC threading errors. |
| **Phase 7** | Upload Video Page | Drag-and-drop works; 1-click sample video buttons (`Hello`, `Thank you`) process and output predictions in $< 2$s. |
| **Phase 8** | Recognition History Page | Confirmed signs log with timestamps; category filter works; CSV export downloads valid file. |
| **Phase 9** | Model Evaluation Page | Top-1 (93.68%) and parameters (2,530,801) load dynamically from JSON; images render with zoom modal. |
| **Phase 10** | Settings Page | Adjusting thresholds does not reload WebRTC camera; "Reset to Defaults" restores 0.70/0.15/3. |
| **Phase 11** | Micro-Interactions | Focus outlines visible on keyboard navigation; buttons show active pressed states. |
| **Phase 12** | Responsive QA | Zero horizontal overflow at 1920px, 1440px, 768px, and 390px viewports. |
| **Phase 13** | Accessibility QA | WCAG 2.2 AA contrast verified; ARIA live region announces confirmed sign. |
| **Phase 14** | Final Verification | All 35 existing unit tests pass; Streamlit app launches with zero console errors. |
