# SignBridge AI — Page-by-Page Redesign Blueprint (P12.17)

> **Preservation Guarantee:** All 6 existing routes, underlying Phase 1 / Phase 2 models, and `P12.16` fingerspelling state transitions remain functionally intact. This blueprint specifies exact structural and visual upgrades per workspace.

---

## Global Shell Upgrade (Applies to All 6 Pages)

1. **Single Authoritative Header:** Keep [shell.py:render_top_header](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/shell.py#L202) as the sole page heading (`<h1>` + Breadcrumb + Active Mode/Device Telemetry Pill). Remove redundant duplicate `<h1>` blocks from `upload_video.py`, `model_evaluation.py`, and `settings.py`.
2. **Mode-Aware Telemetry Pill:** Reflect both active engine readiness (`Phase 1 Ready` / `Phase 2 Baseline` / `Phase 2 Canonical v2`) rather than showing only `best.pt`.
3. **Clean Sidebar:** Remove duplicate device/model block from sidebar footer (keeping compact Version + working Settings/Documentation route jump instead of dead cyan `<span>Documentation</span>`).

---

## Page A: Overview / Dashboard (`app/views/overview.py`)

### Target Layout & Hierarchy
1. **Hero + Product Visual (`1.25 : 0.95`):**
   - Left: Crisp `36px` headline + plain-language explanation distinguishing **Isolated Word Signs (Production Phase 1)**, **Alphabet & Fingerspelling (Experimental Phase 2)**, and **Continuous Sentence Research (In Development — Not Production)** + Primary CTA (`Start Live Translation`) & Secondary CTA (`Upload Video`).
   - Right: Reintroduce the cleaned Kinematic Vector Visual (`visuals.py` — updated text labels supporting both `108-D` Phase 1 and `128-D` Phase 2 without misleading `100%` runtime claims) OR a sleek **Capability Readiness Card** with zero redundant CTA duplication directly underneath.
2. **Streamlined Quick-Start Strip (`P1`):** Replace double-stacked hero buttons + large workspace cards with concise 2-card mode launchers highlighting **what each mode handles** (`Word Signs vs Fingerspelling`) directly clickable/actionable cleanly.
3. **4-Column System Readiness Strip (`P0`/`P1`):**
   - Shorten `col_s4` value from `"Real-Time Webcam Processing"` (overflowing `26px` text) to **`Active • WebRTC`** (`subtext: MediaPipe Hands & Upper Body`).
   - Fix `TEXT_MUTED` labels to `#8A99B2` (`5.68:1`).
4. **Verified Benchmarks + Research Boundaries (`P1`):**
   - Keep `Phase 1 (93.68% Top-1, 95 held-out videos)` card with clear `Offline Held-Out Benchmark` badge.
   - Add concise truthful research status pill: `Continuous Sentence ISL (Stage A P12.x): Experimental Research Only — Native-Signer Pilot Planned (Not Deployed)`.
5. **Recent Activity Preview:** Aggregate **both** Phase 1 (`webrtc_state` + `uploaded_history`) AND Phase 2 (`alphabet_shared_state` completed words) so recent activity never appears falsely empty after fingerspelling.

---

## Page B: Live Translate (`app/views/live_translate.py`)

### Primary Goal: Uncluttered Camera Stage + MookVani-Clear Two-Tier Output

1. **Asymmetric Focal Split (`1.35 : 0.95` desktop, Camera First on mobile):**
   - **Left Stage (Camera Workspace):**
     - Crisp status header bar (`LIVE CAMERA • WORD SIGNS` or `ALPHABET & NUMERALS` + active device chip).
     - Prominent WebRTC video feed with clean optional HUD overlay (respecting Settings HUD/mirror flags once wired!).
     - Compact collapsed `Framing & Signing Guide` drawer below feed (`st.expander`).
   - **Right Stage (Recognition & Builder Workspace):**
     - **Step Pipeline Strip:** `1. Hand Detected → 2. Stabilizing → 3. Stable Ready → 4. Committed` (`12px`, `#8A99B2` base, `#38CFFF` active).
     - **Unified Recognition Card** *(replaces inline duplicated HTML using upgraded `render_recognition_card`)*:
       - Clear 1-word status badge (`STANDBY`, `NO HAND • BUFFER SAFE`, `UNCERTAIN`, `UNSTABLE`, `STABLE • READY`, `COMMITTED • HOLD LOCKED`).
       - `32px` candidate glyph/sign + normalized `MODEL SCORE` bar + Top-3 candidate bars.
       - **Phase 2 Mode:** Clearly separates **Candidate Prediction** (ephemeral live frame telemetry) from **Committed Character Buffer** (`[ B ] [ O ] [ O ] [ K ]` discrete chips) and **Completed Words** (`BOOK`, `LETTER`)!
     - **Ergonomic Control Hierarchy (Phase 2):**
       - Primary Bar: `Add Character` (primary cyan, strictly enabled ONLY on `STABLE`) | `Re-arm Repeat` (`disabled` unless locked/committed) | `Pause / Resume`.
       - Editing Bar (`5` clean icon+word buttons): `Delete` | `Undo` | `Space` | `Finish Word` | `Clear`.
       - Optional Correction Strip: Renders `Apply 'BOOK'` chips *below* `Completed Words` when suggestions exist, keeping **Raw Fingerspelling** and **User-Confirmed Text** visually distinct.
     - **Accessibility Enhancement (`P0`):** Connect `render_live_announcer` to Phase 2 committed characters and finalized words (matching Phase 1)!
     - **Performance Fix (`P0`):** Move `vocabulary.csv` read out of the `500ms` `@st.fragment` loop into `@st.cache_data`; keep fragment DOM lightweight so 500ms updates never stutter.
2. **Bottom Section — Synced Session Timeline (`P1`):**
   - Include Phase 1 events, Phase 2 committed tokens/words, and manual refresh / auto-synced counter so users don't wonder why newly recognized signs appear in the Sentence Builder before appearing in the bottom table.

---

## Page C: Upload Video (`app/views/upload_video.py`)

1. **Single Unified Dropzone (`P0`):** Eliminate the stacked duplicate dashed box + `st.file_uploader`. Style Streamlit's native `section[data-testid="stFileUploaderDropzone"]` cleanly with a concise header, exact file size badges (**`Max 20 MB Images (PNG/JPG) • Max 50 MB Videos (MP4/MOV)`**), and error recovery inline.
2. **Balanced Sample Asset Bar (`P1`):** Wrap the `5` Phase 2 sample buttons into a clean `3 + 2` responsive grid (`st.columns(3)` per row) rather than squeezing `5` columns on laptop screens.
3. **Null-Safe `NO_HAND` & `LOW_CONFIDENCE` Result Handling (`P0`):**
   - Fix `lbl_val = res.get("label") or "Unknown"` so failed/no-hand uploads never render `"Character 'None'"` or invalid `RecognizedToken(label=None)`.
   - Hide `"Add to Fingerspelling Buffer"` on `NO_HAND` / `LOW_CONFIDENCE`; show clear `"Re-upload / Try Sample"` primary recovery action on failed detection.
4. **Clearer Terminology (`P1`):** Rename `"Continuous Recognized-Token Sequence (P1 Interface)"` to **`Recognized Output Token`** (`Isolated Clip Output`) so users do not mistake single-clip classification for continuous multi-sign recognition.
5. **Mode Switch Guard:** Preserve staged clip compatibility notice (or confirm reset cleanly) when toggling between Phase 1 and Phase 2.

---

## Page D: Model Evaluation (`app/views/model_evaluation.py`)

1. **Responsive `3 × 2` KPI Grid (`P1`):** Replace cramped `st.columns(6)` metric strips with `2` rows of `3` cards (`st.columns(3)`) so numeric telemetry and subtexts stay legible at `1024px–1440px`.
2. **Clean Tabbed Navigation (`Phase 1 Production` | `Phase 2 Experimental` | `Continuous Research Status`):**
   - Preserve exact Phase 1 (`93.68%`) and Phase 2 (`58.33%` Signer 6 baseline, `0` numeral test samples, `2`-sample DTW caution) numbers.
   - Add a **read-only Experimental Continuous Research (`P12.8–P12.14`) disclosure tab/card** summarizing verified Stage A status (`84.68%–89.19%` unseen native-deaf Signer 7 TER; data governance verified; native-signer pilot awaiting IRB approval — explicitly badged **`EXPERIMENTAL RESEARCH — NOT IN PRODUCTION APP`**).
3. **Clean Arrow-Compatible Dataframes (`P0`):** Keep `Test Precision`, `Test Recall`, and `Test F1-Score` strictly numeric (`None` rendered cleanly as `"—"` via Streamlit `column_config.NumberColumn`) alongside an `Evaluation Split` status column so native table sorting works without mixed `str`/`float` errors!
4. **Chart Visual Parity (`P2`):** Regenerate or style Phase 1 confusion matrix / convergence charts cleanly in dark `#0A0F1C` palette matching Phase 2's plot container.

---

## Page E: Recognition History (`app/views/history.py`)

1. **Immediate Crash Fix (`P0`):** Fix `history.py:126` parameter mismatch (`description=` and `icon_name=` instead of `message=` and `icon=`) so empty History loads cleanly without `TypeError`.
2. **Truthful Persistence Banner (`P1`):** Add a concise `info` banner noting: *"Session History is stored in active browser session memory only and clears on page reload. Use Export CSV to save records locally."*
3. **Unified Phase 1 + Phase 2 Timeline (`P1`):** Merge Phase 2 fingerspelled words (`Completed Words`) and uploaded/live characters into `get_aggregated_history` with a `Mode` filter (`All`, `Phase 1 Word Signs`, `Phase 2 Fingerspelling`, `Upload`), removing the broken `"RawScore = 0.85"` silent fallback (`use N/A -> Unknown` if unparseable).
4. **Meaningful KPI Replacement (`P1`):** Replace cross-session truncated `"Translated Sentence"` (`col4`) with **`Latest Confirmed Phrase`** or **`Last Session Activity`**.
5. **Accessible Destructive Confirm (`P0`):** Render `Yes, Clear All Records` using the WCAG-compliant Danger style (`#DC3E59` / `#FFFFFF`) rather than primary cyan.

---

## Page F: Settings (`app/views/settings.py`)

1. **Remove Non-Functional Decorative Controls (`P0`):**
   - Either wire `Mirror Webcam Video Horizontally` (`cv2.flip(img, 1)`) & `Render Skeletal Landmarks HUD Overlay` into `live_shared_config` + `LiveTranslateVideoProcessor.recv()`, OR explicitly mark/remove non-wired toggles so zero controls mislead users.
   - Remove the non-functional `Interface Density` radio unless wired to a genuine CSS density class (`body.sb-dense`).
2. **Harmonize Scope & FPS Copy (`P0`):**
   - Update `About SignBridge` (`line 551`) from `Phase 2 (Production)` to **`Phase 2 (Experimental Alphabet & Fingerspelling)`** matching Overview and Model Evaluation.
   - Replace conflicting `"fixed optimal rate of 15.0 FPS"` notice with accurate per-pipeline specs (`Live WebRTC: adaptive browser FPS; Upload Phase 1: 15.0 FPS temporal resampling`).
3. **Unified Session Purge (`P0`):** Include `alphabet_shared_state` and `alphabet_constructed_text` in both the `Current Session Records` count and the `Purge All Session Records` action, using Danger button styling on confirmation.
4. **Group Card Containment (`P1`):** Use clean card grouping (`render_settings_card`) or Streamlit bordered containers (`st.container(border=True)`) so section descriptions and their controls live inside the **same** visual surface instead of separated boxes.
5. **Relocate Developer Motion Audit (`P2`):** Move `render_motion_evaluation_card()` (Three.js/Vanta/GSAP/Lenis architectural notes) out of end-user `General Preferences` into an optional `Developer Diagnostics` expander inside `About SignBridge`.
