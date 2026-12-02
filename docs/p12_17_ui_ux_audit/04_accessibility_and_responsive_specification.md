# SignBridge AI — Accessibility (WCAG 2.2 AA) & Responsive Specification (P12.17)

> **Status Note:** All responsive layouts and accessibility remediations marked **`PROPOSED`** below are design specifications for the upcoming implementation phase. Only items explicitly noted as `EXISTING` are present in the current codebase; live pixel inspection was **not verified visually** due to Chrome DevTools unavailability (`DevToolsActivePort` missing).

---

## Part 1: WCAG 2.2 AA Accessibility Specification

### 1.1 Exact Color Contrast Remediation Matrix

WCAG 2.2 AA requires **`>= 4.5:1`** for normal text (`< 18px` bold / `< 24px` regular) and **`>= 3.0:1`** for large text, active UI borders, and graphical indicators.

| Element / Pair | v1.0 Hex Colors | Measured v1.0 Ratio | v1.0 Status | **Proposed v2.0 Colors** | **Proposed Ratio** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Primary headings/values on Surface | `#F5F7FC` on `#151D32` | `15.63:1` | **PASS** (Keep) | `#F5F7FC` on `#151D32` | `15.63:1` |
| Body/descriptions on Surface | `#9BAAC2` on `#151D32` | `7.12:1` | **PASS** (Improve) | `#A5B4CC` on `#151D32` | `7.92:1` |
| Muted labels on Canvas (`#0B1020`) | `#75839A` on `#0B1020` | `4.93:1` | Pass | `#8A99B2` on `#0B1020` | `6.41:1` |
| Muted labels on Surface (`#151D32`) | `#75839A` on `#151D32` | **`4.36:1`** | **FAIL AA** | **`#8A99B2` on `#151D32`** | **`5.68:1`** |
| Muted labels on Elevated (`#1B2740`) | `#75839A` on `#1B2740` | **`3.88:1`** | **FAIL AA** | **`#8A99B2` on `#1B2740`** | **`5.04:1`** |
| Secondary Indigo badge/link text | `#7167FF` on `#151D32` | **`4.06:1`** | **FAIL AA** | **`#948DFF` text on `#151D32`** | **`5.64:1`** |
| Danger Button (`.sb-btn-danger`) | `#FFFFFF` on `#FF647C` | **`2.85:1`** | **CRITICAL FAIL** | **`#FFFFFF` on `#DC3E59`** *(or `#070B14` on `#FF647C`)* | **`4.72:1`** *(or `6.72:1`)* |
| Primary CTA Button | `#070B14` on `#38CFFF` | `10.81:1` | **PASS** (Keep) | `#070B14` on `#38CFFF` | `10.81:1` |
| Disabled buttons (`opacity: 0.4`) | `opacity: 0.4` | `< 2.5:1` | **Poor Legibility** | Explicit `#111829` bg / `#7E8CA4` text (no `0.4` washout; AA exempt disabled, kept legible) | `~4.4:1` |

### 1.2 Screen Reader & Non-Color State Redundancy
- **Phase 2 Live Announcer (`P0`):** `render_live_announcer` (`feedback.py:85`) currently announces only Phase 1 confirmations (`live_translate.py:1170`). **`PROPOSED`:** Wire ARIA `aria-live="polite"` announcements whenever Phase 2 transitions into `STABLE`, commits a character (`"Added character B"`), finalizes a word (`"Completed word BOOK"`), or loses hand tracking (`"No hand detected; buffer preserved"`).
- **Redundant Status Cues:** Every recognition badge (`STANDBY`, `NO HAND`, `UNCERTAIN`, `UNSTABLE`, `STABLE`, `COMMITTED`) pairs distinct **color + Lucide SVG icon + uppercase text label**, ensuring colorblind users never rely on hue alone.
- **Emoji Cleanup:** Replace raw emojis in core status headings and disabled indicators (`🚫` in `overview.py:386`, `⚠️` in inline boxes) with declarative SVG icons paired with `aria-hidden="true"` so screen readers do not announce noisy Unicode names before critical warnings.

### 1.3 Keyboard Navigation, Focus & Touch Targets
- **Focus Indicators (`EXISTING` / `RETAINED`):** `:focus-visible { outline: 2px solid #38CFFF; outline-offset: 2px; }` (`midnight_signal.css:476`), plus expanding coverage to custom radio pills, expander headers (`summary`), and `st.download_button`.
- **Touch Target Sizing (WCAG 2.5.8 Target Size Minimum & Enhanced Mobile `>= 44px`):**
  - *Current gap:* Desktop buttons use `40px`, `.sb-btn-sm` uses `32px`, and WebRTC `START`/`STOP` + slider thumbs (`16px` in `midnight_signal.css:1312`) fall below `24–44px` touch comfort on touchscreens.
  - *`PROPOSED`:* Enforce `min-height: 44px` on all Live Translate action controls (`Add Character`, `Re-arm Repeat`, `Delete`, `Undo`, `Space`, `Finish Word`, `Clear`), `20px` visual / `44px` hit-area padding on sliders, and `min-height: 36px` (`>= 24px` WCAG AA) on secondary chips.
- **Form Labels & Controls:** Replace `"collapsed"` invisible labels on grouped toolbar filters (`history.py:159–174`, `settings.py:227`) with concise accessible captions or screen-reader labels paired with explicit helper descriptions.

### 1.4 Typography, Reduced Motion & Error Recovery
- **Readable Scale:** Eliminate sub-`12px` text (`10px` pipeline bars, `10px` telemetry captions in `midnight_signal.css:981, 1055`); enforce `>= 12px` minimum label size, `14px` standard body, and `max-width: 68ch` on prose explanations.
- **Reduced Motion (`EXISTING` + `PROPOSED` Guard):** `@media (prefers-reduced-motion: reduce)` (`midnight_signal.css:1472`) disables CSS transitions, and `motion.py` skips Vanta/GSAP tweens when enabled. Ensure progress bars and WebRTC status pills remain readable without animated pulses.
- **Error Identification & Recovery:** Whenever upload codec validation, webcam permissions, or model loading fails, show specific remediation guidance + one-click recovery (`Reset Upload`, `Fallback to Baseline Engine`), never silent failures or `"Character 'None'"`.

---

## Part 2: Responsive Layout Specification (Proposed)

> **Audit Note on Current Responsive CSS:** `midnight_signal.css:1329–1469` targets `div[data-testid="column"]`, whereas modern Streamlit emits `div[data-testid="stColumn"]`. Additionally, `<480px` sets `width: 100%` on every `.stButton`, vertically elongating the 5-button fingerspelling toolbar. All targets below define the **proposed responsive behavior**.

### 2.1 Breakpoint Layout Matrix

| Viewport Tier | Width Range | Sidebar Navigation | Multi-Column Behavior | Live Translate Camera & Controls | Charts & Tables |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Desktop** | `>= 1440px` | Expanded `250px` fixed dark sidebar | Full 4-col Overview metrics (`col_s1..4`); `3×2` Model Eval KPI grid (replacing `6`-col squeeze); `1.35 : 0.95` Camera Split | Side-by-side webcam (`left`) + compact Finger­spelling Studio (`right`); `620px` max webcam height; timeline synced underneath | Full-width `1540px` container cap; side-by-side confusion matrix + inspector |
| **Laptop** | `1024px – 1439px` | Expanded or collapsible `230px` sidebar | 4-col Overview (`compact` value strings); `3×2` Model Eval KPI grid; `2×2` upload sample chips | Camera `1.2 : 1.0` split; primary Commit/Re-arm bar visible above fold beside camera | Confusion matrix stacks cleanly if `<1120px`; horizontal-scroll-safe dataframes |
| **Tablet** | `768px – 1023px` | Auto-collapsed hamburger drawer (`stSidebar` collapsed) | All `stHorizontalBlock` flex-wrap into **`2`-column (`calc(50% - 8px)`)** grids (`div[data-testid="column"], div[data-testid="stColumn"]`) | Camera **stacks full-width on top** (`16:9` capped `420px` height); Recognition Card + Builder controls sit in balanced `2`-col grid immediately underneath | Confusion matrix stacks above Class Inspector; 2-col metric boxes (`sb-class-metrics-grid`) |
| **Mobile** | `< 768px` *(tested design target `390px`)* | Slide-over Streamlit sidebar drawer (`>= 44px` toggle button) | Single-column (`100%`) stack for cards/KPIs, **EXCEPT** explicit `.sb-compact-action-row` allows `2`-up / `3`-up wrapping (`Delete / Undo`, `Space / Finish / Clear`) so action tools don't bloat vertical scroll | Sticky/compact camera preview (`max-height: 280px`) on top -> Compact Recognition Badge + `Add Character` + `2×2`/`3`-up Editing Grid -> Character Buffer Chips -> Completed Words | Single-column KPI cards; scrollable data tables (`overflow-x: auto` confined inside card, zero page horizontal scroll!) |

### 2.2 Overflow Prevention Rules
1. Never apply fixed pixel widths wider than `300px` on non-wrapping elements inside cards.
2. Apply `min-width: 0; overflow-wrap: anywhere;` to `.sb-metric-value`, `.sb-upload-meta-value`, and `.sb-hero-headline`.
3. Target both `[data-testid="column"]` and `[data-testid="stColumn"]` in responsive CSS media queries (`1024px`, `768px`, `480px`).
4. Constrain `st.dataframe` and `st.pyplot` inside `.sb-card` wrappers with `max-width: 100%; overflow-x: auto;` so `0` horizontal body scrollbar appears at `390px` mobile.
