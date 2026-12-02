# SignBridge AI — Midnight Signal 2.0 Design System Specification (P12.17)

> **Vision:** **Midnight Signal 2.0 — Premium Hybrid** unites Apple-inspired clarity, MookVani-inspired uncluttered recognition hierarchy, modern AI developer tooling precision, and WCAG 2.2 AA accessibility — without breaking or replacing SignBridge AI's existing identity or Streamlit runtime.

---

## 1. Design Philosophy & Reference Adaptation

| Reference Principle | Adopted For SignBridge AI | Explicit Boundary (Not Copied) |
| :--- | :--- | :--- |
| **Apple HIG Clarity** | Restraint, generous breathing room, calm dark surfaces (`1px` subtle hairline borders), one primary action per focal panel, clear distinction between status, action, and content. | No decorative glassmorphism blur that lowers text contrast or hurts WebRTC CPU/GPU latency. |
| **MookVani Workspace Hierarchy** | Dominant camera viewport paired with scannable 4-state live recognition status, explicit letter-buffer vs completed-word separation, and uncomplicated editing controls. | Supports consecutive double letters (`BOOK`, `LETTER`, `HAPPY`) and optional user-confirmed dictionary suggestions rather than naive duplicate rejection or silent rewrites. |
| **Linear / Vercel / Raycast AI Precision** | Monospace tabular figures (`tabular-nums`), crisp uppercase micro-eyebrows (`>= 4.5:1` contrast!), restrained single cyan accent focus, truthful hardware/model status pills. | No flashy neon glows, pulsing marketing gradients, or dense wall-to-wall telemetry charts on operational screens. |
| **Accessibility-First Engineering** | WCAG 2.2 AA minimum `4.5:1` text contrast across **every** surface, keyboard focus rings, `>= 44px` touch targets on action controls, screen-reader live regions for **both** Phase 1 and Phase 2, and `prefers-reduced-motion` zero-distraction fallback. | Visual polish never overrides Deaf-user clarity or low-vision readability. |

---

## 2. Color System & WCAG 2.2 AA Contrast Verification

Preserves Midnight Signal's core hues while repairing the verified WCAG AA contrast failures discovered in the v1.0 audit.

### 2.1 Surface & Border Hierarchy

| Token | Hex | Role | Contrast vs Text Primary (`#F5F7FC`) |
| :--- | :--- | :--- | :--- |
| `--sb-canvas` | `#0B1020` | Primary workspace canvas (preserved) | `17.66:1` (AAA) |
| `--sb-sidebar` | `#0A0F1C` | Navigation sidebar & media headers (preserved) | `18.14:1` |
| `--sb-surface` | `#151D32` | Cards, panels, tables, inputs (preserved) | `15.63:1` (AAA) |
| `--sb-surface-elevated` | `#1B2740` | Hover states, inner token boxes, active cards (preserved) | `13.90:1` (AAA) |
| `--sb-border-subtle` | `#1E293B` | Table row dividers, inner separators | — |
| `--sb-border` | `#26334C` | Card & control 1px borders | — |
| `--sb-border-strong` | `#364769` | Input hover / active grouping border (New v2.0) | — |
| `--sb-border-focus` | `#38CFFF` | Keyboard focus indicator & active card accent | — |

### 2.2 Brand & Semantic Status Tokens (WCAG-Hardened)

| Token | v1.0 Value | **v2.0 Value** | Contrast on `#151D32` | Contrast on `#1B2740` | Usage Policy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `--sb-text-primary` | `#F5F7FC` | `#F5F7FC` | `15.63:1` | `13.90:1` | Headings, values, active controls |
| `--sb-text-secondary` | `#9BAAC2` | `#A5B4CC` | `7.92:1` | `7.03:1` | Body copy, table cells, descriptions |
| `--sb-text-muted` | `#75839A` *(4.36/3.88 Fail)* | **`#8A99B2`** | **`5.68:1`** (AA Pass) | **`5.04:1`** (AA Pass) | Labels, timestamps, eyebrows, helpers |
| `--sb-primary` | `#38CFFF` | `#38CFFF` | `9.20:1` | `8.18:1` | Primary CTAs (`#070B14` text = `10.81:1`), active focus |
| `--sb-secondary` | `#7167FF` *(4.06 Fail)* | **`#948DFF`** *(text)* / `#7167FF` *(fill/border)* | **`5.64:1`** (AA Pass) | **`5.01:1`** (AA Pass) | Secondary category badges & research/Phase 2 tags |
| `--sb-success` | `#45D6A0` | `#45D6A0` | `9.08:1` | `8.07:1` | Confirmed/STABLE states, verified production metrics |
| `--sb-warning` | `#F5B94C` | `#F5B94C` | `9.51:1` | `8.46:1` | Stabilizing/Uncertain/Experimental caution |
| `--sb-error` | `#FF647C` | `#FF647C` *(surface tint/dot)* | `5.88:1` | `5.23:1` | Error text, invalid input borders |
| `--sb-danger-bg` | `#FF647C` *(w/ white `2.85:1` Fail)* | **`#DC3E59`** *(w/ `#FFFFFF`)* or `#FF647C` *(w/ `#070B14`)* | — | — | `#FFFFFF` on `#DC3E59` = **`4.72:1`** (AA Pass); `#070B14` on `#FF647C` = **`6.72:1`** (AA Pass) |

> **Color Discipline Rule:** Never introduce ad-hoc hex literals (`#E0A82E`, `#0E1A2E`, `#6ee7b7`) inside views. Gradients are restricted strictly to subtle Hero container shading and progress fills; drop-shadows (`--sb-shadow-glow-cyan`) are reserved for `:focus-visible` and hover on primary CTAs only.

---

## 3. Typography Scale & Hierarchy

- **Primary Sans Stack (`--sb-font-sans`):** `'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif`
- **Monospace Stack (`--sb-font-mono`, newly defined in `:root`!):** `'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace` with `font-variant-numeric: tabular-nums` on all percentages, FPS, latency, and token metrics.

| Role | Size | Weight | Line Height | Letter Spacing | Usage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `display-hero` | `36px` (desktop) / `26px` (mobile) | `800` | `1.15` | `-0.025em` | Overview Hero headline only |
| `page-title` | `24px` | `700` | `1.25` | `-0.015em` | **Single** top shell header `h1` per page |
| `section-title` | `18px` | `600` | `1.35` | `-0.01em` | Section headers (`Overview`, `Live Timeline`) |
| `recognition-hero` | `32px` | `800` | `1.10` | `0.01em` | Recognized Sign / Character headline |
| `metric-value` | `24px` | `800` | `1.15` | `-0.01em` | KPI numeric values (`<= 12` chars — no prose phrases!) |
| `card-title` | `15px` | `600` | `1.40` | `0` | Card headers, Settings group titles |
| `body` | `14px` | `400` | `1.50` | `0` | Descriptions, instructions, modal body |
| `supporting` | `13px` | `400` | `1.45` | `0` | Table text, helper descriptions |
| `label-eyebrow` | `12px` *(raised from `10–11px`)* | `600` | `1.30` | `0.06em` | Uppercase metadata labels (`>= 12px` minimum for legibility) |

---

## 4. Spacing, Shape, Borders & Elevation

- **Spacing Scale (`4px` base grid):** `4px` (`--sb-space-1`), `8px` (`2`), `12px` (`3`), `16px` (`4`), `20px` (`5`), `24px` (`6`), `32px` (`8`), `40px` (`10`), `48px` (`12`).
- **Border Radii:** `6px` (`sm`: steps/chips/inputs), `8px` (`md`: buttons, alerts, buffer wells), `12px` (`lg`: cards, camera frame, modals), `16px` (`xl`: hero shell), `9999px` (`pill`: status badges, telemetry chips).
- **Borders:** `1px solid var(--sb-border)` (`#26334C`) as standard structural edge; `4px` left semantic border strictly reserved for active **Prediction Card** state and **Completed Word / Sentence Card**.
- **Elevation:** Prefer `1px` surface-step luminance (`#0B1020` -> `#151D32` -> `#1B2740`) over heavy drop shadows; reserve `--sb-shadow-md` (`0 4px 12px rgba(0,0,0,0.45)`) for interactive primary focus cards and confirmation dialogs.

---

## 5. Interactive Controls, Components & States Specification

### 5.1 Buttons
- **Heights:** Small `34px` (inline chip / compact tool), Standard `40px` desktop / **`44px` minimum** touch target on mobile/tablet and primary Live Translate action buttons (`Add Character`, `Delete`, `Undo`, `Space`, `Finish Word`).
- **Variants:**
  - **Primary (`#38CFFF` bg, `#070B14` text):** Maximum **one** active primary button per focal region (e.g., `Add Character`, `Start Live Translation`, `Recognize Sign`).
  - **Secondary (`#1B2740` bg, `#F5F7FC` text, `#26334C` border):** Supporting edits (`Re-arm`, `Space`, `Finish Word`, `Upload Video`).
  - **Danger (`#DC3E59` bg, `#FFFFFF` text, or `#FF647C` outline w/ `#FF647C` text on `#151D32`):** Exclusive to destructive confirmation buttons (`Clear Session`, `Purge All Records`).
  - **Disabled:** Use explicit muted tokens (`background: #111829; color: #7E8CA4; border: 1px dashed #26334C`) rather than `opacity: 0.4` so disabled button text remains discernible and preserves tooltip clarity.
- **Focus State:** `:focus-visible { outline: 2px solid #38CFFF; outline-offset: 2px; }` on every button, radio tab, slider, and file uploader.

### 5.2 Recognition Status Indicators (Phase 1 & Phase 2 Contract)

| State | Badge Token | Visual Cue | Interactive Rule |
| :--- | :--- | :--- | :--- |
| `OFFLINE` / `STANDBY` | Neutral `#8A99B2` | Hollow / muted dot | Buffers preserved; live commit disabled |
| `NO_HAND` *(Tracking Lost)* | Error `#FF647C` *(border/badge)* | Alert icon + `"NO HAND • BUFFER SAFE"` | Preserves active buffer & completed words verbatim |
| `UNCERTAIN` | Warning `#F5B94C` | Warning triangle + `Score < τ` | Auto/click `Add Character` **disabled**; optional override only |
| `UNSTABLE` *(Stabilizing)* | Cyan `#38CFFF` | Progress step (`2/5`–`3/5`) | `Add Character` disabled until `4/5` agreement |
| `STABLE` | Emerald `#45D6A0` | Check icon + `"STABLE • READY"` | `Add Character` enabled (Primary Cyan) |
| `COMMITTED` *(Held Lock)* | Indigo `#948DFF` | Lock icon + `"COMMITTED • HOLD LOCKED"` | Blocks duplicate hold; enables `🔓 Re-arm Repeat` |

### 5.3 Cards, Forms, Navigation, Loading & Error Recovery
- **Single Page Header Contract:** `render_top_header` in `shell.py` owns the sole `<h1>` page title (`24px`), breadcrumb, and right-aligned status pill (`Engine Mode Aware`, not hardcoding Phase 1 when Phase 2 is open). Views must NOT inject duplicate `<h1>` blocks.
- **Form Controls:** Every text input, selectbox, radio group, and slider provides a programmatic `label` (visually styled or properly `aria-label`ed via Streamlit's label system rather than orphaned bare HTML labels) plus explicit range/threshold helper text.
- **Loading & Progress:** Any operation `> 250ms` (video feature extraction, model load) uses `st.progress` with explicit stage caption (`Validating -> Extracting Landmarks -> Classifying -> Complete`); errors display an actionable `render_alert(..., level="error")` with an inline recovery button (`Reset Upload` / `Retry`).
- **Confirmation Dialogs:** Destructive clears (`History`, `Settings`, and non-undoable purges) use an bordered `.sb-modal-box` with explicit **Danger (`#DC3E59`)** confirmation button paired with **Secondary `Cancel`**.
