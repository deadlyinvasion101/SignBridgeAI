# SignBridge AI — Streamlit Component & Styling Architecture (P12.17)

> **Design Constraint:** Remains 100% native to **Streamlit + Python + centralized Midnight Signal CSS (`app/styles/midnight_signal.css`)**. Zero migration to React or FastAPI.

---

## 1. Duplicated UI Code Identified in Audit

1. **Duplicate Header Markup:** Identical 15-line eyebrow + `<h1>` + subtitle + badge blocks are copy-pasted in `upload_video.py:261`, `model_evaluation.py:120`, and `settings.py:176`, duplicating `shell.py:render_top_header`.
2. **Duplicate `_safe_render_html` Helper:** Defined identically in both `cards.py:19` and `model_evaluation.py:42`.
3. **Bypassed Reusable Components:** `cards.py:render_prediction_card` and `buttons.py:render_action_button` exist in `app/components/`, yet `live_translate.py` and `upload_video.py` write 250+ lines of raw bespoke inline HTML for recognition cards, progress bars, top-3 predictions, and telemetry grids.
4. **Bespoke Injected Colors:** Hardcoded hex strings (`#E0A82E`, `#0E1A2E`, `#1C2D4A`, `#0B111E`, `#75839A`) scatter across views instead of importing `tokens.py`.
5. **Monolithic View File (`live_translate.py`):** Mixes background `ThreadSafeLiveConfig` / `ThreadSafeSignState` / `ThreadSafeAlphabetState`, `LiveTranslateVideoProcessor` WebRTC OpenCV loop, Phase 1 UI, Phase 2 UI, and Timeline UI inside a single 1,620+ line module.

---

## 2. Target Component Architecture (`SignBridgeAI/app/`)

```text
app/
├── app.py                        # Slim router + cached model loaders + global state bootstrap
├── styles/
│   └── midnight_signal.css       # Consolidated tokens (:root), base overrides, semantic classes, responsive media queries
├── components/
│   ├── __init__.py               # Public component exports
│   ├── tokens.py                 # Single source of truth for v2.0 WCAG-compliant colors, spacing, type
│   ├── icons.py                  # Vector Lucide SVG icons (expanded: lock, unlock, undo, delete, space, pause, play)
│   ├── html_utils.py             # Single shared render_html_block() replacing duplicate _safe_render_html()
│   ├── shell.py                  # render_sidebar(), render_top_header() (mode-aware telemetry pill, sole <h1>)
│   ├── feedback.py               # render_status_badge(), render_alert(), render_empty_state(), render_live_announcer(), render_confirm_dialog()
│   ├── buttons.py                # Variant tokens + danger styling fix + touch-target sizing helper
│   ├── cards.py                  # render_metric_card(), render_telemetry_card(), render_recognition_card(), render_token_well_card()
│   ├── camera_workspace.py       # Extracted reusable webcam header/footer/status bar + LiveTranslateVideoProcessor module import
│   ├── evaluation_charts.py      # Shared dark-mode matplotlib/st charts & numeric class tables for Model Evaluation
│   └── motion.py                 # Reduced-motion safe Vanta/GSAP helpers (developer card decoupled from user Preferences)
└── views/
    ├── overview.py               # Uses cards + tokens + optional visuals
    ├── live_translate.py         # Orchestrates Phase 1 & Phase 2 layouts cleanly (~50% smaller after extracting workers/cards)
    ├── upload_video.py           # Unified dropzone, cached samples, Upload -> Buffer bridge
    ├── model_evaluation.py       # Responsive 3x2 KPI strips, numeric Arrow tables, P1/P2/Experimental Continuous tabs
    ├── history.py                # Unified P1 + P2 session aggregator + fixed empty state + danger modal
    └── settings.py               # Wired functional settings inside st.container(border=True) groups
```

---

## 3. Specification of Key Consolidated Components

### A. Single Page Header (`shell.py:render_top_header`)
- Props: `active_route: str`, `checkpoint_path: Path`, `active_mode_badge: Optional[str] = None`.
- Renders breadcrumb (`WORKSPACE / LIVE TRANSLATE`), **only `<h1>` on page** (`24px`), subtitle (`13px` `--sb-text-secondary`), and compact pill group (`Engine Status`, `Compute Device`).

### B. Unified Recognition Card (`cards.py:render_recognition_card`)
- Replaces separate Phase 1 (`live_translate.py:917`), Phase 2 (`live_translate.py:1402`), and Upload (`upload_video.py:922`) HTML cards with one parameterized component:
  - Inputs: `domain_label`, `status_key` (`OFFLINE | PAUSED | NO_HAND | UNCERTAIN | UNSTABLE | STABLE | COMMITTED`), `display_value`, `score`, `score_label` (`"RAW MODEL CONFIDENCE"` or `"MODEL SCORE"`), `top3`, `helper_caption`.
  - Automatically enforces strict color + icon + text redundancy (never color-only!) matching Midnight Signal 2.0 status matrix.

### C. Separated Buffer & Word Output Panels (`cards.py:render_token_well_card`)
- **Active Character Buffer Panel:** Renders individual character/numeral chips (`font-family: var(--sb-font-mono)`) + raw string + token count badge.
- **Completed Words Panel:** Renders finalized raw words (`STATUS_SUCCESS`), optional user-confirmed corrected words (`PRIMARY_CYAN`) strictly separated beneath a `1px` divider, and explicit opt-in suggestion buttons.

### D. Accessible Confirmation Modal (`feedback.py:render_confirm_dialog`)
- Replaces duplicated `.sb-modal-box` HTML in `history.py:227` and `settings.py:511`.
- Uses semantic danger confirm button (`#DC3E59` w/ `#FFFFFF`) + outline Cancel button + focusable warning summary (`role="alertdialog"` semantics in container).

### E. CSS Consolidation Rules (`midnight_signal.css`)
- Define missing `--sb-font-mono` and `--sb-duration-fast` in `:root`.
- Replace `.sb-btn-danger` white-on-`#FF647C` (`2.85:1`) with white-on-`#DC3E59` (`4.72:1`) and raise `--sb-text-muted` to `#8A99B2` (`5.68:1` on Surface).
- Scope mobile column stacking cleanly to both `div[data-testid="column"]` and `div[data-testid="stColumn"]` inside Streamlit flex grids, avoiding `width: 100%` button forcing on multi-button action bars by scoping `.sb-compact-action-row` appropriately.
- Ensure `st.container(border=True)` inherits `--sb-surface` background and `--sb-border` `1px` radius cleanly across Streamlit versions.

---

## 4. State Separation Principles (Live & Upload)

- Keep `ThreadSafeLiveConfig`, `ThreadSafeSignState`, and `ThreadSafeAlphabetState` strictly free of `st.session_state` inside `recv()` (preserving existing thread-safety regression test invariants).
- Unify Phase 2 session mutations (`commit`, `rearm`, `delete`, `undo`, `space`, `finish_word`, `apply_correction`, `clear`) strictly inside `FingerspellingSessionManager` (`src/alphabet/session.py`), keeping `st.session_state.alphabet_constructed_text` & `alphabet_history` strictly read-only mirrors populated from `alphabet_state.get_snapshot()`.
- Move `configs/vocabulary.csv` loading behind `@st.cache_data` so `500ms` WebRTC UI fragments incur zero disk reads.
