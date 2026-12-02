# SignBridge AI — Complete UI/UX Audit (P12.17)

> **Audit Scope & Verification Basis (2026-11-25):** Complete line-by-line inspection of [app.py](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/app.py), [midnight_signal.css](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/styles/midnight_signal.css), `.streamlit/config.toml`, all 7 files in `app/components/`, and all 6 page modules in `app/views/`.
>
> **Live Browser Inspection Status:** **NOT VERIFIED LIVE** — Streamlit started locally at `http://localhost:8509`, but Chrome DevTools MCP could not attach (`DevToolsActivePort` missing / Chrome remote debugging unavailable). Consequently, live WebRTC rendering, pixel layout wrapping, and live canvas screenshots are explicitly marked as unverified, while every code, CSS, accessibility contrast ratio, and functional defect below is verified directly from source files.

---

## Executive Audit Summary

SignBridge AI already possesses a strong visual foundation (**Midnight Signal** dark palette, Lucide outline SVG icon library, truthful benchmark disclaimers, non-blocking thread-safe WebRTC state containers, and the `P12.16` Phase 2 fingerspelling session state machine). However, organic feature growth across Phase 1, Phase 2, and `P12.x` has produced **three systemic friction clusters** keeping the application below a commercial `9+/10` bar:

1. **Broken or Misleading Functionality (`P0`):**
   - **Critical runtime bug in Recognition History:** [history.py:126–130](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/views/history.py#L126-L130) calls `render_empty_state(title=..., message=..., icon=...)`, whereas [feedback.py:66–70](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/feedback.py#L66-L70) defines parameters `(title, description, icon_name)`. Opening History with zero recorded events raises a `TypeError` crash.
   - **Non-wired Settings controls:** `Interface Density` (`settings.py:451`), `Mirror Webcam Video Horizontally` (`settings.py:412`), and `Render MediaPipe Skeletal Landmarks HUD Overlay` (`settings.py:420`) mutate `st.session_state` or nothing at all without reaching `LiveTranslateVideoProcessor.recv()`.
   - **Incomplete Purge & Missing Phase 2 History:** History (`history.py:36`) and Settings Purge (`settings.py:527`) read/clear Phase 1 `webrtc_state` + `uploaded_history` while ignoring Phase 2 `alphabet_shared_state` fingerspelling events.
2. **WCAG 2.2 AA Contrast & CSS Token Defects (`P0`/`P1`):**
   - `#75839A` (`TEXT_MUTED`) measures **`4.36:1`** on `#151D32` (`SURFACE`) and **`3.88:1`** on `#1B2740` (`SURFACE_ELEVATED`) — failing the `4.5:1` AA threshold across telemetry labels, helper texts, and empty states.
   - `#FFFFFF` on `#FF647C` (`.sb-btn-danger`, [midnight_signal.css:1287](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/styles/midnight_signal.css#L1287)) measures **`2.85:1`** (critical failure even for large text).
   - `#7167FF` (`SECONDARY_INDIGO`) text on `#151D32` measures **`4.06:1`** (fails `4.5:1` for `11px` badges and hover buttons).
   - `--sb-font-mono` ([midnight_signal.css:1067](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/styles/midnight_signal.css#L1067)) and `--sb-duration-fast` ([midnight_signal.css:1203](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/styles/midnight_signal.css#L1203)) are referenced without `:root` declarations.
3. **Architecture & Hierarchy Inconsistency (`P1`):**
   - Double headers (`shell.py:202` + duplicate `<h1>` blocks inside `upload_video.py`, `model_evaluation.py`, and `settings.py`).
   - `1,620+`-line `live_translate.py` mixing background OpenCV/WebRTC workers with dual-engine UI rendering, redundant legacy `render_prediction_card` / `render_action_button` helpers bypassed in favor of inline HTML, and inconsistent FPS (`15.0` vs `25.0` vs `30.0`) & Phase 2 (`Experimental` vs `Production`) wording across pages.

---

## Global Shell, Navigation & Cross-Page Audit

| Severity | Finding | Evidence |
| :--- | :--- | :--- |
| **High** | **Duplicate Page Headers:** Global header renders breadcrumb + title, then Upload Video, Model Evaluation, and Settings render a second large `<h1>` banner. | `shell.py:211–227`, `upload_video.py:261–271`, `model_evaluation.py:120–139`, `settings.py:176–198` |
| **Medium** | **Redundant Telemetry Chrome:** Sidebar footer repeats the exact `ENGINE READY` + device label already pinned in the top header; sidebar `"Documentation"` span is styled cyan (`#38CFFF`) like a link but is non-interactive. | `shell.py:178–193`, `shell.py:217–226` |
| **Medium** | **Phase-Blind Shell Status:** Global shell only inspects `checkpoints/best.pt` (Phase 1), even when the active workspace is Phase 2 (`Alphabet & Numerals`). | `app.py:174–180`, `shell.py:105–126` |
| **High** | **Contrast Failures on Semantic & Muted Tokens:** `TEXT_MUTED` (`3.88–4.36:1`), `SECONDARY_INDIGO` (`4.06:1`), and `.sb-btn-danger` (`2.85:1`) fail WCAG 2.2 AA; `button:disabled` `opacity: 0.4` renders disabled controls nearly unreadable. | `tokens.py:23–33`, `midnight_signal.css:250, 1287, 1298` |
| **Medium** | **Unverified Live Layout / Broken Responsive Selector:** Live browser screenshot verification could not run (`DevToolsActivePort` missing). In CSS, `div[data-testid="column"]` targets legacy Streamlit test IDs (`stColumn` in newer Streamlit releases) and mobile `<480px` stacks 100%-width buttons aggressively. | `midnight_signal.css:1340–1463` |

---

## Screen-by-Screen Audit (All 6 Pages)

### A. Overview / Dashboard ([overview.py](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/views/overview.py))
*Live verification: **Not verified visually (DevTools unavailable)**; audited via source inspection.*

1. **Current Design Assessment:** Clean 8-section landing flow (Hero + System Profile, Quick Launchers, Hardware/Engine Metrics, Phase 1 Verified Benchmarks, Capability Matrix, Recent Activity, Compact Footer).
2. **Strengths to Preserve:** Honest benchmark disclaimers (`93.68%` offline held-out test, `lines 257–261`), transparent separation of `Phase 1 Operational` vs `Phase 2 Baselines (Experimental)` (`lines 336–393`), clean `use_container_width` CTAs.
3. **Visual Problems:**
   - **Medium:** `col_s4` (`line 238`) renders `"Real-Time Webcam Processing"` in `.sb-metric-value` (`26px`, `800` weight), overflowing/wrapping to 2–3 lines inside a 4-column strip alongside short values (`ENGINE READY`, `CPU Mode`, `2,530,801`).
   - **Low:** Module docstring (`line 4`) & [visuals.py](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/visuals.py) define a hero Kinematic Landmark SVG that was replaced inline by a static `System Profile` card (`lines 76–112`), leaving `visuals.py` orphaned.
4. **Usability Problems:**
   - **Medium:** Primary hero buttons and immediately below them Workspace Launcher cards both route to the exact same two pages (`Live Translate` & `Upload Video`) within one viewport scroll, creating redundant CTAs instead of exposing Phase 1 vs Phase 2 quick entry or a quick `"View Benchmarks"` secondary jump.
5. **Accessibility Problems:**
   - **High:** `sb-metric-label` (`#75839A` on `#151D32`, `4.36:1`) and `.sb-overview-footer` (`#75839A`) fail `4.5:1`; `Phase 2 Baselines` uses a raw emoji `🚫` (`line 386`) instead of a crisp accessible Lucide vector icon + ARIA-clean label.
6. **Information Hierarchy Problems:**
   - **Medium:** `render_recent_activity_section` (`lines 411–425`) omits live Phase 2 fingerspelling completions (`alphabet_shared_state`), so a user finishing `"BOOK"` in Live Translate sees `"No Recent Activity"` on returning to Overview.
   - **Low:** Does not explicitly surface a single concise **"Research Track: Experimental Continuous ISL (P12.x — In Development, Not Production)"** line item alongside Phase 1/2 capabilities.
7. **Inconsistent Components:** Hero right card uses `.sb-capability-card` inline HTML with bespoke padding (`lines 81–110`) instead of a reusable component.
8. **Interaction Problems:** `render_workspace_cards` puts interactive buttons *below* `.sb-workspace-card` hover boxes (`lines 132–157`), so hovering/clicking the card title does nothing (only the bottom button navigates).
9. **Performance Considerations:** Good overall (`st.cache_resource` handles model loading cleanly); reading `configs/vocabulary.csv` inside an `st.expander` (`line 306`) is lightweight (`25` rows) and safe.
10. **Specific Redesign Recommendations:** Replace `Real-Time Webcam Processing` metric text with concise `Active (30 FPS)` (`P1`), consolidate redundant Launchers vs Hero CTAs (`P1`), fix `TEXT_MUTED` contrast (`P0`), merge Phase 2 completions into Recent Activity (`P1`), and use `visuals.py` cleanly as an optional expandable architecture diagram or sleek hero telemetry panel (`P2`).

---

### B. Live Translate ([live_translate.py](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/views/live_translate.py))
*Live verification: **Not verified visually (DevTools unavailable)**; audited via full 1,620+ line source inspection.*

1. **Current Design Assessment:** Asymmetric 65/35 (`1.35 : 0.95`) split pairing live WebRTC video + OpenCV HUD on the left with a 500ms-polled recognition/builder column on the right, plus a full-width Session Activity Timeline below. `P12.16` significantly improved Phase 2 fingerspelling workflow integrity.
2. **Strengths to Preserve:** Thread-safe `ThreadSafeLiveConfig`, `ThreadSafeSignState`, and `ThreadSafeAlphabetState` (`lines 51–497`); explicit separation of predictions from confirmed results; `P12.16` explicit commit/re-arm lock, separated Active Character Buffer vs Completed Words, multi-step Undo, optional user-confirmed dictionary suggestions, and `render_live_announcer` (`lines 990`).
3. **Visual Problems:**
   - **Medium:** Right-hand column density is high in Phase 2 (`Pipeline Bar + Recognition Card with Top-3 + Auto-Commit Toggle + Commit Row + Edit Row + Character Buffer Card + Completed Words Card + Suggestions + Dynamic J/Z Expander + Coverage Expander`), threatening to push the Character Buffer / Completed Words below the webcam fold on `1024–1366px` laptops.
   - **Low:** Phase 1 renders hardcoded inline `#E0A82E` (`line 1087`) instead of `STATUS_WARNING` (`#F5B94C`).
4. **Usability Problems:**
   - **High:** `Session Activity Timeline` (`lines 1660–1720`) sits outside `@st.fragment(run_every="500ms")`, meaning newly confirmed live signs do **not appear in the bottom timeline until a manual full-page interaction triggers a Streamlit rerun**!
   - **Medium:** Clicking Top-3 suggestion override buttons (`lines 1455`) is visually indistinguishable between `STABLE` confirmation vs low-confidence `UNCERTAIN` manual override aside from small text above the row.
5. **Accessibility Problems:**
   - **High:** Phase 2 pipeline indicator (`.sb-debouncer-steps`, `10px`, `#75839A` on `#1B2740` = **`3.88:1`**) fails WCAG contrast and tiny `10px` uppercase font impairs readability; status relies heavily on colored badges/emojis (`✍️`, `🔓`, `⎵`, `⌫`) without `aria-label` or screen-reader announcements for Phase 2 character commits (`render_live_announcer` is only called in Phase 1 at line `1170`, **omitted in Phase 2!**).
   - **High:** Disabled controls inherit `opacity: 0.4` (`midnight_signal.css:1298`), making disabled `Add Character` / `Re-arm` / `Undo` labels dim (`< 3:1`).
6. **Information Hierarchy Problems:**
   - **Medium:** Header badge `CANONICAL v2 (91.7% UNSEEN CANDIDATE)` (`line 704`) presents a headline percentage inside a small workspace badge without dataset/split context (Signer 6 `24` A–Y letters, `0` numeral test samples).
   - **Medium:** Phase 2 subheader mixes `Alphabet & Numerals` controls with `"Word Signs"` settings synced silently from `Settings`.
7. **Inconsistent Components:** Neither Phase 1 nor Phase 2 uses `render_prediction_card` from `cards.py` (`cards.py:59`) or `render_action_button` from `buttons.py` (`buttons.py:84`), duplicating raw HTML strings inline across both branches (`~260` lines of repeated markup).
8. **Interaction Problems:**
   - **High:** Switching between `Word Signs (Phase 1)` and `Alphabet & Numerals (Phase 2)` inside the radio triggers `st.rerun()`, and because `st.columns([1.35, 0.95])` wraps `webrtc_streamer` with key `"signbridge-isl-streamer"`, users must ensure WebRTC isn't stalled by browser focus loss; additionally, `TemporalDebouncer` is re-instantiated on every page rerun (`line 718`) even though the background thread keeps the factory instance (misleading code pattern).
   - **Medium:** Mobile `<480px` `.stButton > button { width: 100% !important }` forces the 5-button row (`Delete / Undo / Space / Finish Word / Clear`) into a 5-row vertical stack.
9. **Performance Considerations:**
   - **High:** `@st.fragment(run_every="500ms")` re-runs `render_live_recognition_panel` twice per second while WebRTC processes video on a worker thread, re-building large HTML strings and checking `Path.exists()` (`vocab_csv` at line `1096`) on every 500ms tick inside the fragment! Moving `vocab_csv` loading into `@st.cache_data` eliminates repeated disk I/O at 2 Hz.
10. **Specific Redesign Recommendations:** Group Phase 2 controls into a compact cohesive `Fingerspelling Studio` rail with keyboard-friendly sizing (`P1`), add `render_live_announcer` to Phase 2 character/word commits (`P0`), cache `vocab_csv` outside the 500ms fragment (`P0`), elevate Timeline inside a lightweight synced status summary (`P1`), and harmonize badge claims (`P1`).

---

### C. Upload Video ([upload_video.py](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/views/upload_video.py))
*Live verification: **Not verified visually (DevTools unavailable)**; audited via source inspection.*

1. **Current Design Assessment:** Two-step workspace (Dropzone + Sample Chips -> Staged Preview & Telemetry + Inference Result + Token Sequence). Clean logical progression.
2. **Strengths to Preserve:** Pre-inference file size, extension, OpenCV codec, and 0-frame validation (`validate_video_file`, `validate_image_file`); clean temp-file cleanup (`_cleanup_temp_file`); explicit Phase 1 attention curve (`st.line_chart`) and Phase 2 dynamic J/Z warning.
3. **Visual Problems:**
   - **Medium:** Two-step dropzone renders **both** a custom dashed HTML hero box (`.sb-upload-dropzone-card`) **and** Streamlit's native `st.file_uploader` dropzone (`lines 330–354`) stacked one atop the other — creating visual confusion over where to drop files!
   - **Medium:** Phase 2 renders `5` built-in sample buttons in a single horizontal row (`st.columns(5)`, line `440`), squishing button labels on `<1280px` screens.
4. **Usability Problems:**
   - **High:** Phase 2 dropzone text (`line 325`) advertises `Max 50 MB` for `JPG / PNG / MP4 / MOV`, whereas line `360` enforces `MAX_IMAGE_SIZE_MB = 20` (`20 MB`) for images — causing unexpected validation failures on `21–49 MB` images.
   - **High:** Line `709` (`lbl_val = res.get("label", "Unknown")`) assigns `None` when `res` contains `"label": None` (`NO_HAND` or `LOW_CONFIDENCE` failure), populating `Translation` as `"Character 'None'"` (`line 724`) and logging `"None"` / `None` cleanly suppressed at line `733` (`if res.get("label"):`) only partially while `tok.label` receives `None`!
5. **Accessibility Problems:**
   - **Medium:** Telemetry grid values (`line 536`) truncate long filenames with `white-space: nowrap; text-overflow: ellipsis` at `12px` without a `title` tooltip attribute for keyboard/hover inspection.
6. **Information Hierarchy Problems:**
   - **Medium:** Result view splits Phase 1 / Phase 2 card + telemetry, then appends `"Continuous Recognized-Token Sequence (P1 Interface)"` (`line 1043`), whose title `"Continuous"` risks confusing users into thinking the uploaded isolated clip performed continuous sentence segmentation (when it contains 1 isolated token!).
7. **Inconsistent Components:** Uses custom duplicate top header (`lines 261–271`), inline HTML telemetry grid (`lines 532–561`) instead of `render_telemetry_card`, and Phase 2 uploaded characters added via `"Add to Fingerspelling Buffer"` have no inline view of the current buffer on the Upload page without navigating back to `Live Translate`.
8. **Interaction Problems:**
   - **Medium:** Switching `Word Signs` <-> `Alphabet & Numerals` wipes staged media (`reset_upload_workspace()`) silently without feedback. On error during inference (`line 634`, `747`), `st.error` lacks a direct `"Try Another File"` reset CTA unless user scrolls up to `"Remove / Replace Media"`.
9. **Performance Considerations:** Good overall; Phase 1 samples video frames at `15 FPS` and shows `st.progress`, though `time.sleep(0.1)` (`lines 585, 727`) adds minor artificial delay before rerun.
10. **Specific Redesign Recommendations:** Collapse duplicate dropzone into a single clear `st.file_uploader` framed inside one card (`P0`), fix `None` token creation on `NO_HAND` uploads and display accurate `20 MB Image / 50 MB Video` limits (`P0`), rename `"Continuous Recognized-Token Sequence"` to `"Recognized Output Token(s)"` (`P1`), and use `2–3` column wrapping for Phase 2 sample chips (`P1`).

---

### D. Model Evaluation ([model_evaluation.py](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/views/model_evaluation.py))
*Live verification: **Not verified visually (DevTools unavailable)**; audited via source inspection.*

1. **Current Design Assessment:** Strongest research transparency page in the app — honest held-out metrics, methodology caveats, interactive class inspector, confusion matrix, generalization gap chart, and dynamic J/Z disclosure.
2. **Strengths to Preserve:** Grounded metric loading from disk (`test_evaluation_report.json`, `evaluation_metrics.json`, `training_history.json`); clear disclosure of Signer 6 `0` numeral samples, Digit `0` exclusion, and `2`-sample Dynamic J/Z caveat (`lines 395–402, 835–839`).
3. **Visual Problems:**
   - **High:** `6`-column KPI metric row (`st.columns(6)`, `lines 199, 437`) is far too narrow on laptops (`1024–1366px`), squeezing `26px` values (`"Top-1 Accuracy"`, `"Held-Out Test"`) and creating asymmetric wrapping at tablet width (`768px`).
   - **Medium:** Phase 1 Confusion Matrix (`line 250`) and Training Curves (`line 364`) load static pre-rendered `.png` artifacts, whereas Phase 2 plots native dark-mode Matplotlib (`#0A0F1C`) and interactive Streamlit charts — visual discontinuity between tabs.
4. **Usability Problems:**
   - **High:** Phase 2 per-class table (`lines 640–703`) inserts mixed string values (`"Untested"`, `"0.50 (DTW)"`) into float numeric columns (`Test Precision`, `Test F1-Score`), breaking column-header sorting inside Streamlit's interactive dataframe and risking Arrow serialization warnings!
5. **Accessibility Problems:**
   - **Medium:** `sb-class-metrics-grid` uses `#75839A` labels on `#1B2740` (`3.88:1`, fails `4.5:1`), and Matplotlib Phase 2 confusion matrix omits cell value annotations or accessible tabular alternative right beside the plot (`7px` tick labels on 24×24 matrix can blur on dense displays).
6. **Information Hierarchy Problems:**
   - **Medium:** No third sub-view or summary banner clarifying the **Experimental Continuous ISL Track (`P12.8–P12.14`)** vs Production (`Phase 1` & `Phase 2`), and Phase 2 Evaluation loads only the `Baseline` `evaluation_metrics.json` (`58.33%`) without comparing `Canonical v2` or stating explicitly that `Canonical v2` metrics live in separate experiment reports.
7. **Inconsistent Components:** Duplicates top header (`lines 120–139`), defines a private `_safe_render_html` identical to `cards.py`, and uses custom `.sb-class-metrics-grid` instead of unified metric tiles.
8. **Interaction Problems:** Radio switcher + 4 tabs preserve clean separation, though selecting `"Numeral"` or `"0"` in Class Inspector shifts layout height noticeably when metric boxes disappear (`lines 615–631`).
9. **Performance Considerations:** `st.pyplot(fig)` in Phase 2 Tab 1 renders synchronously on tab load; caching figure generation or passing cached confusion matrix JSON avoids redundant Matplotlib draws across reruns.
10. **Specific Redesign Recommendations:** Replace `st.columns(6)` with a responsive `3×2` grid (`P1`), convert `"Untested"` / `"0.50 (DTW)"` strings into `None`/`NaN` numeric columns + an explicit `"Evaluation Split Scope"` column (`P0`), add explicit `"Experimental Continuous Research Status (Not Production)"` disclosure card (`P1`), and harmonize dark chart theming (`P2`).

---

### E. Recognition History ([history.py](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/views/history.py))
*Live verification: **Not verified visually (DevTools unavailable)**; audited via source inspection.*

1. **Current Design Assessment:** Intended as an audit log aggregating live webcam + upload recognitions with summary metrics, search/filter/sort toolbar, CSV export, and two-step purge modal.
2. **Strengths to Preserve:** Two-step destructive delete confirmation modal (`.sb-modal-box`, `lines 226–254`); CSV export (`st.download_button`, `line 212`).
3. **Visual Problems:**
   - **Medium:** Single duplicated `180px`/`auto` dataframe lacks row-level status badges or grouping by word/sentence, and `.sb-history-card` (`midnight_signal.css:1085`) was designed in CSS but never used.
4. **Usability Problems:**
   - **Critical (`P0` Bug):** `render_empty_state(title=..., message=..., icon=...)` (`lines 126–130`) passes wrong keyword arguments (`message` and `icon` instead of `description` and `icon_name`), crashing the Recognition History page with a `TypeError` whenever no events have been logged yet!
   - **High (`P0`/`P1` Data Gap):** `get_aggregated_history` (`lines 36–81`) ignores `st.session_state.alphabet_shared_state` and `alphabet_history`, so **live Phase 2 fingerspelled characters and completed words never appear in Recognition History**, and `Clear Session History` (`lines 242–250`) does not clear Phase 2 fingerspelling buffers!
   - **Medium:** Summary card `Translated Sentence` (`line 138`) concatenates ALL historical live + uploaded signs across disparate runs into one giant `translator.translate(all_sign_names)` string truncated to `22` characters (`display_sent[:22] + "..."`), producing nonsensical multi-session mashups.
5. **Accessibility Problems:**
   - **High:** Search box and filter selectboxes (`lines 156–175`) use `label_visibility="collapsed"` without clear visible grouping; `Yes, Clear All Records` destructive confirm button renders as cyan `type="primary"` (`line 242`) rather than danger/semantic styling, risking accidental confirmation by color intuition!
6. **Information Hierarchy Problems:**
   - **High:** No disclosure that session history is **ephemeral in-memory only (`st.session_state`)** — refreshing the browser or restarting Streamlit discards all history despite CSV export messaging.
7. **Inconsistent Components:** Does not render `.sb-shell-header` suppression cleanly; uses `render_search_input` import (`line 33`) but calls raw `st.text_input` (`line 156`) instead!
8. **Interaction Problems:** Clearing history (`line 245`) leaves the Phase 1 `debouncer` in `live_translate` reset only on next stream frame, and `RawScore` fallback (`line 69`: `except ValueError: raw_c = 0.85`) silently fabricates an `85%` score (`Confirmed`) if confidence string parsing fails!
9. **Performance Considerations:** Lightweight for `<1,000` session rows; `pd.DataFrame(records).to_csv(...)` exports raw table including internal `RawScore` helper column.
10. **Specific Redesign Recommendations:** **Fix `render_empty_state` signature immediately (`P0`)**, remove `0.85` fallback fabrication (`P0`), integrate Phase 2 `alphabet_shared_state` into unified History + Clear (`P1`), disclose **In-Session Only (Ephemeral)** persistence clearly (`P1`), and change `"Translated Sentence"` KPI to `"Latest Session Phrase"` or `"Active Session"` (`P1`).

---

### F. Settings ([settings.py](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/views/settings.py))
*Live verification: **Not verified visually (DevTools unavailable)**; audited via source inspection.*

1. **Current Design Assessment:** Clean 2-column sub-navigation (`1.0 : 3.2`) organized into 6 functional categories (`Recognition & Debouncer`, `Camera & Video`, `General Preferences`, `Hardware & Telemetry`, `Data & Privacy`, `About SignBridge`).
2. **Strengths to Preserve:** Real PyTorch/CUDA/CPU/MediaPipe/checkpoint size inspection (`get_system_telemetry`, `lines 60–143`); preset-to-slider bidirectional synchronization (`lines 253–349`); Phase 2 `Baseline` vs `Canonical v2` coupled validation; explicit Privacy & Local Execution disclosure (`lines 492–497`).
3. **Visual Problems:**
   - **Medium:** `_render_group_header` renders an empty bordered `.sb-settings-group-card` box *above* its controls (`lines 35–44, 235`), leaving sliders and radios floating outside the card on the raw `#0B1020` canvas rather than grouped *inside* surfaces!
4. **Usability Problems:**
   - **High (Non-Functional Decorative Controls):**
     - `Interface Density` (`lines 451–456`: `"Comfortable"`, `"Compact"`) is unbound and changes zero spacing tokens.
     - `Mirror Webcam Video Horizontally` (`line 412`) and `Render MediaPipe Skeletal Landmarks HUD Overlay` (`line 420`) store booleans in `st.session_state` that `LiveTranslateVideoProcessor` **never reads or applies**.
   - **High (Contradictory / Inaccurate Copy):**
     - `About SignBridge` (`line 551`) claims `Phase 2 (Production)`, directly contradicting `overview.py` (`Phase 2 Baselines (Experimental)`).
     - `Camera Pipeline Notice` (`line 431`) states `"fixed optimal rate of 15.0 FPS"`, conflicting with `30 FPS` copy on Overview and `25 FPS` timestamp math in `live_translate.py`.
   - **High:** `Data & Privacy` count (`lines 500–502`) & Purge (`lines 527–529`) ignore Phase 2 `alphabet_shared_state` and `alphabet_constructed_text`.
5. **Accessibility Problems:**
   - **Medium:** Sub-navigation radio (`line 223`) hides its label (`label_visibility="collapsed"`); disabled `Visual Theme` selectbox (`line 443`) looks like an interactive control until clicked.
   - **Medium:** Destructive `Yes, Purge Session Records` uses primary cyan styling (`line 526`) instead of accessible danger styling (`#070B14` on corrected error red).
6. **Information Hierarchy Problems:**
   - **Medium:** `General Preferences` embeds `render_motion_evaluation_card()` (`line 459` — detailing Three.js/Vanta/GSAP/Lenis developer architecture decisions), cluttering end-user settings with engineering R&D logs.
7. **Inconsistent Components:** Duplicates page header (`lines 176–198`); inline HTML checkpoint card (`lines 396–399`) uses unregistered hex colors `#0E1A2E` / `#1C2D4A`.
8. **Interaction Problems:** Moving between Settings and Live Translate works smoothly via `st.session_state`, EXCEPT `Camera & Video` checkboxes imply live video changes that do not take effect.
9. **Performance Considerations:** `get_system_telemetry` imports `psutil` and checks CUDA cleanly when `Hardware & Telemetry` is selected.
10. **Specific Redesign Recommendations:** Remove or genuinely wire `Mirror Webcam`, `HUD Overlay`, and `Interface Density` (`P0` — per rule: no decorative controls!); reconcile `Phase 2 Experimental` & `FPS` copy (`P0`); extend Purge to cover Phase 2 fingerspelling buffers (`P0`); relocate `render_motion_evaluation_card` to technical/about docs (`P1`); wrap section controls visually under cohesive headers (`P1`).
