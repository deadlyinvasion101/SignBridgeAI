# SignBridge AI — Staged Implementation Roadmap (P12.17)

> **Execution Strategy:** Ship UI/UX upgrades incrementally across `3` strictly scoped phases (`Phase A -> Phase B -> Phase C`) after supervisor/product sign-off. Every phase must leave all `343+` automated tests passing and **zero** changes to trained `.pt` checkpoints, MediaPipe pipelines, or Phase 1/Phase 2 model inference logic.

---

## Priority Overview (`P0 / P1 / P2`)

- **`P0 — Essential` (Reliability, Functional Bugs, Accessibility Barriers):** Fix `history.py` `render_empty_state` crash, wire or remove dead Settings controls, fix WCAG 2.2 AA contrast failures (`#8A99B2` muted, `#DC3E59` danger, `#948DFF` indigo text), unify History & Settings Purge across Phase 1 + Phase 2, add Phase 2 ARIA live announcer, collapse duplicate Upload dropzone, fix `None` upload token label, and make Phase 2 Evaluation table columns strictly numeric.
- **`P1 — High Value` (Hierarchy, Navigation, Layout, Components):** Single global shell header (`shell.py`), consolidated `render_recognition_card` + `render_token_well_card` + `render_confirm_dialog`, responsive `[data-testid="stColumn"]` + `3×2` KPI grids, Live Translate timeline sync + `@st.cache_data` vocabulary optimization, truthful Experimental Continuous (`P12.x`) card in Overview & Model Evaluation, and unified copy (`FPS`, `Phase 2 Experimental`).
- **`P2 — Refinement` (Visual Polish, Diagrams, Secondary Ergonomics):** Dark-theme parity for Phase 1 confusion matrix & training plots, optional keyboard shortcut hints inside Live Translate, streamlined Kinematic Hero card (`visuals.py` reintegration), and developer motion notes moved cleanly out of user Preferences.

---

## Stage 1 — Foundation, Critical Bug Fixes & Design Tokens (`P0`)

**Goal:** Eliminate runtime bugs, non-functional UI controls, and WCAG 2.2 AA contrast failures without altering layouts dramatically.

| Deliverable | Target Files | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **1.1 Token & CSS Hardening** | `app/components/tokens.py`, `app/styles/midnight_signal.css`, `app/components/buttons.py` | None | `--sb-text-muted: #8A99B2` (`>= 5.04:1`), `--sb-secondary-text: #948DFF` (`>= 5.01:1`), `.sb-btn-danger` (`>= 4.72:1`), `--sb-font-mono` & `--sb-duration-fast` defined in `:root`, legible disabled button contrast, `[data-testid="stColumn"]` responsive rules added. |
| **1.2 Fix Crashes & Broken Bindings** | `app/views/history.py`, `app/views/upload_video.py`, `app/views/settings.py`, `app/views/live_translate.py` | `1.1` | `history.py:126` uses `(title, description, icon_name)` (empty History renders with 0 errors); `upload_video.py` shows `20 MB Image / 50 MB Video` and handles `NO_HAND` without `"Character 'None'"`; `settings.py` either wires `Mirror Webcam` + `HUD Overlay` into `LiveTranslateVideoProcessor.recv()` or removes unimplemented controls (`Interface Density`). |
| **1.3 Unified History, Purge & Accessibility Announcer** | `app/views/history.py`, `app/views/settings.py`, `app/views/live_translate.py` | `1.2` | `History` aggregates & `Purge` clears both Phase 1 & Phase 2 (`alphabet_shared_state`); `render_live_announcer` fires on Phase 2 commits/completions; `vocabulary.csv` cached outside 500ms loop; `model_evaluation.py` numeric dataframe columns free of mixed `"Untested"` strings. |

**Verification Gate 1:** Full `pytest SignBridgeAI/tests` passes + new automated UI regression tests verify `render_empty_state`, History aggregation/purge, Upload `NO_HAND` handling, and Settings `live_shared_config` propagation.

---

## Stage 2 — Component Consolidation & Page Hierarchy Redesign (`P1`)

**Goal:** Achieve **Midnight Signal 2.0** consistency, MookVani-grade Live Translate clarity, and responsive tablet/mobile ergonomics.

| Deliverable | Target Files | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **2.1 Unified Shell & Eliminated Duplicate Headers** | `app/components/shell.py`, `app/app.py`, `app/views/*.py` | Stage 1 | Only `render_top_header` outputs `<h1>` (`24px`); top pill adapts to active Phase 1 vs Phase 2 mode; dead sidebar `"Documentation"` text replaced with concise interactive Help/About link; shared `html_utils.py` replaces duplicate `_safe_render_html`. |
| **2.2 Shared Cards, Dialogs & Upload Polish** | `app/components/cards.py`, `app/components/feedback.py`, `app/views/upload_video.py`, `app/views/settings.py` | `2.1` | `render_recognition_card`, `render_token_well_card`, and `render_confirm_dialog` replace raw view HTML; single clean Upload dropzone; Settings controls cleanly grouped inside bordered surfaces; Settings `About` & `Overview` wording harmonized (`Phase 2 Experimental`, accurate FPS, truthful `Experimental Continuous P12.x` status). |
| **2.3 Live Translate Studio Ergonomics & Responsive Pass** | `app/views/live_translate.py`, `app/views/overview.py`, `app/views/model_evaluation.py`, `app/styles/midnight_signal.css` | `2.2` | Overview KPI `Active • WebRTC` fits 1 line cleanly; Model Eval uses `3×2` KPI grids + `Continuous Research` disclosure tab; Live Translate splits candidate telemetry vs Buffer vs Completed Words cleanly; Timeline syncs cleanly; verified zero horizontal overflow across `1440px`, `1024px`, `768px`, and `390px` in live browser. |

**Verification Gate 2:** Live browser screenshot verification across all `6` routes × `4` viewports (`1440`, `1024`, `768`, `390`) + WCAG automated contrast/focus audit + `pytest SignBridgeAI/tests` green.

---

## Stage 3 — Visual Refinement & Polish (`P2`)

**Goal:** Elevate research presentation polish without adding UI bloat or breaking simplicity.

| Deliverable | Target Files | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| **3.1 Dark-Themed Phase 1 Charts** | `app/components/evaluation_charts.py`, `app/views/model_evaluation.py` | Stage 2 | Phase 1 confusion matrix & training curves match `#0A0F1C` / `#151D32` palette cleanly alongside accessible hover/table views. |
| **3.2 Hero Visual & Developer Info Hygiene** | `app/components/visuals.py`, `app/views/overview.py`, `app/views/settings.py` | Stage 2 | Kinematic SVG refreshed (`Phase 1 108-D` + `Phase 2 128-D`) if retained in Hero; `render_motion_evaluation_card` moved out of user General Preferences into collapsed `Developer Notes`. |
| **3.3 Subtle Keyboard & Accessibility Hints** | `app/views/live_translate.py` | Stage 2 | Optional concise signing/button tooltip hints (`title`/`help`) with `prefers-reduced-motion` preserved cleanly. |

**Verification Gate 3:** Final full regression (`pytest`), protected checkpoint SHA256 audit, and UX sign-off checklist (`9+/10` target score).
