# SignBridge AI — Midnight Signal Design System Specification

**Document Version:** 1.0.0  
**Status:** Approved & Implemented Foundation  
**System Name:** **MIDNIGHT SIGNAL**  
**Role:** Design Systems Architecture & Frontend Engineering Guide  
**Target Platform:** Streamlit 1.67.0 | WebRTC 0.79.1 | PyTorch 2.6.0+cu124  

---

## 1. Design Philosophy & Visual Identity

The **Midnight Signal** design system establishes a commercial-grade, developer-refined interface for **SignBridge AI**. Inspired by the disciplined density of **Linear**, the high-contrast typography of **Vercel**, the dark surface layering of **Supabase**, and the distraction-free workspace composition of **Runway**, Midnight Signal replaces amateur dashboards with a unified, trustworthy AI instrument.

### Core Tenets:
1. **Purposeful Surfaces:** Every background shade communicates elevation and interactivity. No decorative glow or neon bloom without function.
2. **Monochrome First:** Brand accents (Cyan `#38CFFF`, Indigo `#7167FF`) are reserved strictly for high-value user actions, active states, and real-time telemetry.
3. **No Decorative Emojis:** All status, navigational, and informational icons are crisp, vector-based **Lucide outline SVGs** with a consistent `1.75px` stroke width.
4. **Single Source of Truth:** All tokens are centrally defined in [`SignBridgeAI/app/components/tokens.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/tokens.py) and [`SignBridgeAI/app/styles/midnight_signal.css`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/styles/midnight_signal.css).

---

## 2. Official Color Palette & Token Contract

| Token Role | Hex Code | CSS Variable | Python Token | WCAG Ratio vs Canvas | Description |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **Main Canvas** | `#0B1020` | `--sb-canvas` | `CANVAS` | — | Deep navy-black application background. |
| **Sidebar Canvas** | `#0A0F1C` | `--sb-sidebar` | `SIDEBAR` | — | Slightly darker surface for navigation hierarchy. |
| **Primary Surface** | `#151D32` | `--sb-surface` | `SURFACE` | — | Standard card, container, and table row background. |
| **Elevated Surface** | `#1B2740` | `--sb-surface-elevated` | `SURFACE_ELEVATED` | — | Hover states, modals, popovers, and table headers. |
| **Standard Border** | `#26334C` | `--sb-border` | `BORDER` | **2.6:1** | Subtle 1px boundary for cards and input containers. |
| **Subtle Border** | `#1E293B` | `--sb-border-subtle` | `BORDER_SUBTLE` | **1.8:1** | Internal card dividers and secondary borders. |
| **Focus Border** | `#38CFFF` | `--sb-border-focus` | `BORDER_FOCUS` | **9.8:1** | 2px accessible focus ring on active interactive elements. |
| **Primary Cyan** | `#38CFFF` | `--sb-primary` | `PRIMARY_CYAN` | **9.8:1** | Primary buttons, active routes, key telemetry numbers. |
| **Secondary Indigo** | `#7167FF` | `--sb-secondary` | `SECONDARY_INDIGO` | **5.4:1** | Secondary categories, progress gradients, badge accents. |
| **Success Emerald** | `#45D6A0` | `--sb-success` | `STATUS_SUCCESS` | **8.6:1** | Confirmed signs, verified benchmarks, healthy hardware. |
| **Warning Amber** | `#F5B94C` | `--sb-warning` | `STATUS_WARNING` | **9.2:1** | Stabilizing/provisional signs, threshold alerts. |
| **Error Coral** | `#FF647C` | `--sb-error` | `STATUS_ERROR` | **5.8:1** | Dropped frames, corrupt files, critical error states. |
| **Primary Text** | `#F5F7FC` | `--sb-text-primary` | `TEXT_PRIMARY` | **15.4:1** | Headings, confirmed sign displays, high-priority text. |
| **Secondary Text** | `#9BAAC2` | `--sb-text-secondary` | `TEXT_SECONDARY` | **7.6:1** | Body descriptions, form labels, table content. |
| **Muted Text** | `#75839A` | `--sb-text-muted` | `TEXT_MUTED` | **4.8:1** | Timestamps, micro-labels, hardware metadata. |

---

## 3. Typography Hierarchy

Midnight Signal imports **Inter** (weights 400, 500, 600, 700, 800) with a modern system fallback stack:
```css
font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
```

### Scale & Hierarchy Table

| Style Role | Font Size | Weight | Line Height | Tracking | Token Usage | Example Context |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Display Hero** | 36px | 800 (Extrabold) | 1.15 | -0.02em | `TYPOGRAPHY["hero"]` | "SignBridge AI" on Overview |
| **Page Title** | 24px | 700 (Bold) | 1.25 | -0.01em | `TYPOGRAPHY["page_title"]` | "Live Camera Recognition" |
| **Section Title** | 18px | 600 (Semibold) | 1.35 | 0.00em | `TYPOGRAPHY["section_title"]` | "Live Video Feed", "Evaluation Matrix" |
| **Card Title** | 15px | 600 (Semibold) | 1.40 | 0.00em | `TYPOGRAPHY["card_title"]` | "Inference Telemetry", "Recent Detections" |
| **Confirmed Sign** | 34px | 800 (Extrabold) | 1.10 | 0.02em | `TYPOGRAPHY["sign_display"]` | "**HELLO**", "**THANK YOU**" |
| **Numeric Metric** | 26px | 800 (Extrabold) | 1.15 | -0.01em | `TYPOGRAPHY["metric"]` | "**93.68%**", "**25 FPS**" |
| **Body Standard** | 14px | 400 (Regular) | 1.50 | 0.00em | `TYPOGRAPHY["body"]` | System descriptions, documentation |
| **Supporting** | 13px | 400 (Regular) | 1.45 | 0.00em | `TYPOGRAPHY["supporting"]` | Device status, camera resolution notes |
| **Micro Label** | 11px | 600 (Semibold) | 1.30 | 0.05em | `TYPOGRAPHY["label"]` | Status badges, timestamps, table headers |

---

## 4. Spacing Scale & Border Radii

### 4.1 Spacing Grid (4px / 8px Base System)
All component margins, paddings, and column gaps consume standard spacing tokens:

| Token Key | Dimension | Implementation Role |
| :---: | :---: | :--- |
| `--sb-space-1` | 4px | Micro padding, icon-text gap, badge internal padding. |
| `--sb-space-2` | 8px | Button-icon spacing, list row separation. |
| `--sb-space-3` | 12px | Metric card gap, compact container margins. |
| `--sb-space-4` | 16px | Standard card padding, modal inner gutters. |
| `--sb-space-5` | 20px | Elevated card padding, grid column gaps. |
| `--sb-space-6` | 24px | Section separation, top page margins. |
| `--sb-space-8` | 32px | Major layout block gutters. |
| `--sb-space-10` | 40px | Empty-state vertical padding. |
| `--sb-space-12` | 48px | Hero section margins, footer spacing. |

### 4.2 Border Radii & Elevation
- **`--sb-radius-sm` (6px):** Progress bars, small badges, input fields.
- **`--sb-radius-md` (8px):** Standard buttons, metric cards, dropdown menus.
- **`--sb-radius-lg` (12px):** Primary content cards, video canvas containers, upload dropzone.
- **`--sb-radius-xl` (16px):** Dialog modals, hero showcase cards.
- **`--sb-radius-pill` (9999px):** Status badges, circular buttons, toggle handles.

---

## 5. Lucide Outline Icon Standard

Decorative emojis are replaced with **standardized Lucide outline vector icons** via [`SignBridgeAI/app/components/icons.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/icons.py).

### Icon Specifications:
- **Default Stroke Width:** `1.75px`
- **Default ViewBox:** `0 0 24 24`
- **Color Inheritance:** `currentColor` (matches surrounding text or token)
- **Standard Sizes:**
  - Micro: `13px – 14px` (inside badges, metric labels)
  - Standard: `16px – 18px` (buttons, navigation tabs, alert headers)
  - Hero / Empty State: `32px – 48px` (placeholder graphics)

---

## 6. Streamlit Framework-Safe Integration

### 6.1 Native Theme Configuration ([`.streamlit/config.toml`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/.streamlit/config.toml))
Native Streamlit elements inherit Midnight Signal tokens directly at the framework level:
```toml
[theme]
primaryColor = "#38CFFF"
backgroundColor = "#0B1020"
secondaryBackgroundColor = "#151D32"
textColor = "#F5F7FC"
font = "sans serif"
```

### 6.2 Scoped CSS Injection
The stylesheet [`midnight_signal.css`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/styles/midnight_signal.css) is loaded into Streamlit via `inject_design_system()`:
- **No fragile Emotion class hashes** (e.g. `.css-1d391kg` is completely eliminated).
- Selectors target clean custom classes (`.sb-card`, `.sb-metric-card`) or standard stable Streamlit element attributes (`section[data-testid="stSidebar"]`, `button[kind="primary"]`).
- Backward-compatibility aliases (`.metric-card`, `.status-badge`, `.big-sign`) ensure existing app views remain 100% operational while being visually upgraded.
