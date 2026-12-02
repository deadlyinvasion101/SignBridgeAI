# SignBridge AI — Midnight Signal Reusable Component Catalog

**Document Version:** 1.0.0  
**Status:** Approved & Implemented Foundation  
**Design System:** Midnight Signal  
**Package Path:** [`SignBridgeAI/app/components/`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/)  

---

## 1. Overview & Architectural Principles

The SignBridge AI Component Catalog defines the single source of truth for all user-facing interface modules. Every component adheres to:
- **Centralized Design Tokens:** Inherits colors, typography, spacing, and border-radii from [`tokens.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/tokens.py).
- **Zero Inline Hex Codes:** Eliminates scattered inline HTML styles in favor of semantic Midnight Signal CSS classes.
- **Framework Safety:** Guaranteed compatibility with Streamlit 1.67.0, WebRTC background worker threads, and PyTorch CUDA inference.
- **Accessibility (WCAG 2.2 AA):** Strict minimum 4.5:1 text contrast, visible 2px cyan focus rings, and ARIA live regions for dynamically confirmed signs.

---

## 2. Component Contracts

---

### Component 1: `render_metric_card`
- **Source File:** [`SignBridgeAI/app/components/cards.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/cards.py)
- **Purpose:** Displays high-density numeric telemetry (e.g. Test Accuracy, Active FPS, Parameter Counts, Total Detections) in the style of Vercel and Supabase dashboards.
- **Inputs:**
  - `label` (`str`): Metric title (e.g., `"Top-1 Test Accuracy"`). Rendered in uppercase 11px muted text.
  - `value` (`str`): Primary numerical value (e.g., `"93.68%"`). Rendered in 26px bold primary text.
  - `subtext` (`Optional[str]`): Explanatory note or benchmark subset context (e.g., `"89 / 95 Test Videos"`).
  - `icon` (`Optional[str]`): Name of Lucide icon (e.g., `"chart"`, `"cpu"`, `"zap"`).
  - `status_color` (`Optional[str]`): Optional semantic token for value text (`#45D6A0`, `#38CFFF`, `#F5B94C`).
- **Interactive States:**
  - *Default:* `#151D32` surface with subtle `#26334C` 1px border.
  - *Hover:* Background elevates to `#1B2740`; border transitions to Cyan `#38CFFF`.
- **Accessibility:** Text contrast ratio $\ge 14:1$; icon pairs with text label.
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components import render_metric_card, STATUS_SUCCESS

  render_metric_card(
      label="Top-1 Test Accuracy",
      value="93.68%",
      subtext="89 / 95 Held-Out Test Videos",
      icon="chart",
      status_color=STATUS_SUCCESS
  )
  ```

---

### Component 2: `render_prediction_card`
- **Source File:** [`SignBridgeAI/app/components/cards.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/cards.py)
- **Purpose:** The primary real-time inference HUD card. Shows confirmed sign, active gesture status, real-time confidence bar, and Top-3 candidate probability rankings.
- **Inputs:**
  - `confirmed_label` (`Optional[str]`): Confirmed sign name (e.g., `"HELLO"`).
  - `confidence` (`float`): Model confidence score ($0.0 - 1.0$).
  - `top3` (`Optional[List[Tuple[str, float]]]`): Top-3 predicted class names and probabilities.
  - `status` (`str`): Current debouncer state (`"Confirmed"`, `"Stabilizing"`, `"Waiting"`).
  - `provisional_label` (`Optional[str]`): Provisional candidate before debouncer stabilization.
- **Interactive States:**
  - *Confirmed State:* Border-left highlights in Emerald `#45D6A0`; badge shows green dot.
  - *Stabilizing State:* Border-left highlights in Amber `#F5B94C`; progress bar animates.
  - *Idle State:* Border-left highlights in Cyan `#38CFFF`; displays `"Waiting for sign..."`.
- **Accessibility:** Confirmed sign text achieves 15.4:1 contrast on dark surface.
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components import render_prediction_card

  render_prediction_card(
      confirmed_label="THANK YOU",
      confidence=0.985,
      top3=[("Thank you", 0.985), ("Hello", 0.010), ("Alright", 0.005)],
      status="Confirmed"
  )
  ```

---

### Component 3: `render_telemetry_card`
- **Source File:** [`SignBridgeAI/app/components/cards.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/cards.py)
- **Purpose:** Displays structured key-value specifications for hardware (GPU/VRAM), model architecture (BiLSTM + Attention), and dataset subsets.
- **Inputs:**
  - `title` (`str`): Card header (e.g., `"Engine Specifications"`).
  - `metrics` (`Dict[str, str]`): Key-value pairs (e.g., `{"Hardware": "RTX 4050 GPU", "Parameters": "2,530,801"}`).
  - `icon` (`Optional[str]`): Lucide icon name (default `"cpu"`).
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components import render_telemetry_card

  render_telemetry_card(
      title="Hardware & Engine",
      metrics={
          "GPU Device": "NVIDIA GeForce RTX 4050 (6.0 GB)",
          "Architecture": "2-Layer BiLSTM + Bahdanau Attention",
          "Input Tensor": "(1, 64, 108) float32"
      },
      icon="cpu"
  )
  ```

---

### Component 4: `render_status_badge`
- **Source File:** [`SignBridgeAI/app/components/feedback.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/feedback.py)
- **Purpose:** Compact pill badge displaying system health, model phase, or verification status.
- **Variants:**
  - `cyan`: Standard brand badge (e.g. `PILOT 25 CLASSES`)
  - `indigo`: Categorical badge (e.g. `GREETINGS`)
  - `success`: Verification badge (e.g. `VERIFIED BENCHMARK`)
  - `warning`: Threshold or cautionary badge (e.g. `STABILIZING`)
  - `error`: Alert badge (e.g. `FRAME DROPPED`)
- **Inputs:**
  - `text` (`str`): Badge label.
  - `variant` (`str`): One of `"cyan"`, `"indigo"`, `"success"`, `"warning"`, `"error"`.
  - `dot` (`bool`): Whether to display a 6px status indicator circle (default `True`).
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components import render_status_badge

  badge_html = render_status_badge("Verified 93.68%", variant="success", dot=True)
  ```

---

### Component 5: `render_alert`
- **Source File:** [`SignBridgeAI/app/components/feedback.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/feedback.py)
- **Purpose:** Contextual notification banner for user guidance, warnings, or operational alerts.
- **Levels:** `"info"`, `"warning"`, `"error"`, `"success"`.
- **Inputs:**
  - `message` (`str`): Body text.
  - `level` (`str`): Severity level.
  - `title` (`Optional[str]`): Bold headline prefix.
- **Accessibility:** Includes `role="alert"` for screen reader awareness.
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components import render_alert

  render_alert(
      message="Camera connected. Position both hands and upper body inside the frame.",
      level="info",
      title="Ready to Sign"
  )
  ```

---

### Component 6: `render_empty_state`
- **Source File:** [`SignBridgeAI/app/components/feedback.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/feedback.py)
- **Purpose:** Elegant dashed placeholder shown when no video has been uploaded, camera is offline, or history log is empty.
- **Inputs:**
  - `title` (`str`): Primary heading (e.g., `"No Video Uploaded"`).
  - `description` (`str`): Actionable instruction.
  - `icon_name` (`str`): Lucide icon (e.g., `"video"`, `"inbox"`, `"history"`).
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components import render_empty_state

  render_empty_state(
      title="No Confirmed Signs Recorded",
      description="Start the webcam or upload a sign video clip to view recognized ISL gestures.",
      icon_name="history"
  )
  ```

---

### Component 7: `render_live_announcer`
- **Source File:** [`SignBridgeAI/app/components/feedback.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/feedback.py)
- **Purpose:** Invisible, accessible ARIA live region (`aria-live="polite"`) that dynamically announces newly confirmed signs to screen-reader users without creating visual layout clutter.
- **Inputs:**
  - `confirmed_text` (`Optional[str]`): Text of confirmed sign.
- **Accessibility:** Conforms strictly to WCAG 2.2 Success Criterion 4.1.3 (Status Messages).

---

### Component 8: `render_search_input`
- **Source File:** [`SignBridgeAI/app/components/inputs.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/inputs.py)
- **Purpose:** High-contrast search input for filtering vocabulary, history logs, or class benchmarks.
- **Inputs:**
  - `placeholder` (`str`): Input placeholder text.
  - `key` (`str`): Unique Streamlit widget key.
- **Returns:** Current search query string (`str`).

---

### Component 9: `render_sample_clip_chips`
- **Source File:** [`SignBridgeAI/app/components/inputs.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/inputs.py)
- **Purpose:** 1-click test buttons that allow first-time visitors to immediately test model recognition on verified sample clips from `datasets/raw/` without needing to upload their own recordings.
- **Inputs:**
  - `clips` (`List[str]`): List of sample names (e.g., `["Hello", "Thank you", "Father", "Happy"]`).
  - `key_prefix` (`str`): Unique widget key prefix.
- **Returns:** Name of selected sample clip (`Optional[str]`).

---

### Component 10: `get_lucide_svg`
- **Source File:** [`SignBridgeAI/app/components/icons.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/icons.py)
- **Purpose:** Generates standardized Lucide outline SVG markup without emojis.
- **Supported Icons:** `camera`, `video`, `upload`, `chart`, `history`, `settings`, `check`, `check-circle`, `alert`, `info`, `cpu`, `zap`, `search`, `trash`, `download`, `eye`, `refresh`, `sparkles`, `inbox`, `activity`.
- **Inputs:**
  - `name` (`str`): Icon identifier.
  - `size` (`int`): Dimension in pixels (default `16`).
  - `color` (`str`): SVG stroke color (default `"currentColor"`).
  - `stroke_width` (`float`): Vector line width (default `1.75`).
- **Returns:** Well-formed `<svg>...</svg>` HTML string.

---

### Component 11: Button Sizing & Hierarchy
- **Source File:** [`SignBridgeAI/app/components/buttons.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/buttons.py)
- **Button Standards:**
  - **Primary (`button[kind="primary"]`):** High-contrast Cyan `#38CFFF` with dark navy text (`#070B14`) and subtle cyan glow hover.
  - **Secondary (`button[kind="secondary"]`):** Deep surface `#151D32` with 1px `#26334C` border, transitioning to cyan text on hover.
  - **Standard Sizing Scale:**
    - Small: `32px` height (toolbar actions, chips)
    - Medium: `40px` height (standard form submission, search)
    - Large: `44px` height (hero launchers, camera start/stop)

---

### Component 12: `render_sidebar`
- **Source File:** [`SignBridgeAI/app/components/shell.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/shell.py)
- **Purpose:** Primary application navigation sidebar (250px dark surface `#0A0F1C`). Renders the brand block, categorized navigation route groups (`WORKSPACE`, `INSIGHTS`, `PREFERENCES`), active page indicator, and live system status footer.
- **Inputs:**
  - `active_route` (`str`): Currently active route ID (e.g., `"overview"`, `"live_translate"`).
  - `checkpoint_path` (`Path`): Path to the PyTorch `.pt` model checkpoint.
- **Returns:** Currently selected route ID (`str`).
- **Interactive States:**
  - *Active Route:* Styled with primary cyan pill and indicator dot (`● Label`).
  - *Inactive Route:* Styled with secondary surface and clean outline label.
  - *Hover:* Background elevates to `#1B2740` with smooth transition.
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components import render_sidebar

  active_route = render_sidebar(st.session_state.active_route, checkpoint_path)
  ```

---

### Component 13: `render_top_header`
- **Source File:** [`SignBridgeAI/app/components/shell.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/shell.py)
- **Purpose:** Persistent top header banner with hierarchical breadcrumb navigation, active workspace title, real-time model engine health, and verified GPU telemetry pill.
- **Inputs:**
  - `active_route` (`str`): Active route ID.
  - `checkpoint_path` (`Path`): Path to model checkpoint.
- **Header Elements:**
  - Breadcrumb: `<Group> / <Workspace Name>` in 12px secondary text.
  - Page Heading: 20px bold white typography.
  - Model Health Pill: Real status dot + `ENGINE READY` (`#45D6A0`).
  - Hardware Acceleration Pill: Lucide CPU vector icon + `GPU: RTX 4050` or `CPU Mode`.
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components import render_top_header

  render_top_header(active_route, checkpoint_path)
  ```

---

### Component 14: Runtime Hardware & Checkpoint Inspectors
- **Source File:** [`SignBridgeAI/app/components/shell.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/shell.py)
- **Functions:**
  - `get_runtime_device_info() -> Dict[str, str]`: Inspects PyTorch `torch.cuda.is_available()` and device name, returning verified GPU label and color status.
  - `get_model_status_info(checkpoint_path: Path) -> Dict[str, str]`: Checks physical checkpoint existence and file size (> 1 MB), returning status (`ENGINE READY`, `MODEL UNAVAILABLE`), parameter count, and color.
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components import get_runtime_device_info, get_model_status_info

  dev_info = get_runtime_device_info()
  # {'device_label': 'GPU: RTX 4050', 'device_full': 'NVIDIA RTX 4050 (CUDA Active)', 'is_gpu': 'True', 'color': '#45D6A0'}
  ```

---

### Component 15: Route Registry (`ROUTES`)
- **Source File:** [`SignBridgeAI/app/components/shell.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/shell.py)
- **Purpose:** Centralized configuration mapping route IDs to labels, Lucide icons, navigation groups, and workspace subtitles.
- **Registered Routes:**
  1. `overview`: Group `WORKSPACE` — "System metrics & quick action launchers"
  2. `live_translate`: Group `WORKSPACE` — "Real-time camera recognition with MediaPipe & BiLSTM"
  3. `upload_video`: Group `WORKSPACE` — "Isolated ISL sign recognition for pre-recorded clips"
  4. `history`: Group `INSIGHTS` — "Session history log, sentence translations & exports"
  5. `model_evaluation`: Group `INSIGHTS` — "Offline 25-class held-out test benchmarks & confusion matrix"
  6. `settings`: Group `PREFERENCES` — "Detection thresholds, hardware acceleration & preferences"

---

### Component 16: Master Button System (`buttons.py`)
- **Source File:** [`SignBridgeAI/app/components/buttons.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/buttons.py)
- **Purpose:** Provides a unified, accessible, multi-tiered button system adhering to Midnight Signal tokens with tactile feedback and responsive sizing.
- **Standards:**
  - **Sizes:** Small (`32px`), Medium (`40px`), Large (`44px`).
  - **Variants:** Primary (`#38CFFF`), Secondary (`#151D32`), Outline (`transparent` / 1px border), Ghost (borderless), Danger (`#FF647C`).
  - **States:** Default, Hover (cyan glow), Active (`scale(0.98)`), Focus-Visible (2px cyan ring, 2px offset), Disabled (`opacity: 0.45`, `cursor: not-allowed`).
- **Functions:**
  - `get_button_classes(variant: str, size: str, disabled: bool) -> str`: Generates CSS class string.
  - `render_action_button(label: str, variant: str, size: str, icon: Optional[str], key: Optional[str], disabled: bool) -> bool`: Renders native Streamlit button with Midnight Signal styling attributes.
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components.buttons import render_action_button

  if render_action_button("Start Camera Studio", variant="primary", size="large", icon="camera", key="start_cam_btn"):
      st.session_state.camera_active = True
  ```

---

### Component 17: Form & Validated Inputs (`inputs.py`)
- **Source File:** [`SignBridgeAI/app/components/inputs.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/inputs.py)
- **Purpose:** Standardized form controls supporting search filtering, validation feedback, and sample clip selection chips.
- **Functions:**
  - `render_search_input(label: str, placeholder: str, key: str, value: str) -> str`: Accessible search input with Lucide search icon and auto-focus states.
  - `render_validated_text_input(label: str, value: str, placeholder: str, helper_text: Optional[str], error_message: Optional[str], success_message: Optional[str], key: str) -> str`: Validated text input with color-coded feedback and alert/check icons.
  - `render_sample_clip_chips(sample_clips: List[Dict[str, str]], active_sample: Optional[str]) -> Optional[str]`: Interactive chip group for 1-click test clip selection.
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components.inputs import render_search_input, render_validated_text_input

  query = render_search_input(placeholder="Search sign records by gloss or timestamp...", key="hist_search")
  custom_tag = render_validated_text_input(label="Session Label", value="Afternoon Test", success_message="Valid label format", key="tag_input")
  ```

---

### Component 18: Vanta Waves WebGL Hero (`motion.py`)
- **Source File:** [`SignBridgeAI/app/components/motion.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/motion.py)
- **Purpose:** High-performance 3D WebGL wave field embedded into the Overview Hero studio using Three.js r134 and Vanta Waves, styled in Midnight Signal colors.
- **Key Capabilities:**
  - Dynamic fluid wave response to cursor and touch coordinates.
  - Proper memory management: registers `destroy()` cleanup listener on window `beforeunload` to prevent WebGL context exhaustion.
  - Reduced-motion accessibility: automatically detects `prefers-reduced-motion` and renders a smooth static CSS radial gradient instead of WebGL.
  - Ultra-low overhead: $< 2\%$ GPU load, 60 FPS capped.
- **Functions:**
  - `render_vanta_waves_embed(height: int = 240, interactive: bool = True, mouse_controls: bool = True, touch_controls: bool = True) -> None`: Injects the sandboxed WebGL component.
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components.motion import render_vanta_waves_embed

  render_vanta_waves_embed(height=230)
  ```

---

### Component 19: GSAP Micro-Interaction Engine (`motion.py`)
- **Source File:** [`SignBridgeAI/app/components/motion.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/motion.py)
- **Purpose:** Selective GSAP 3 animation utilities for count-up numeric odometers, staggered card entrances, and smooth result transitions.
- **Functions:**
  - `render_gsap_counter_markup(value: float, label: str, suffix: str = "", decimals: int = 2, card_id: str = "counter") -> str`: Produces accessible numeric counters with odometer animation.
  - `render_motion_evaluation_card() -> None`: Embeds the official Motion Engineering evaluation card in Settings / documentation.
  - `get_motion_manifest() -> Dict[str, Any]`: Programmatic access to library statuses (Vanta.js APPROVED, GSAP APPROVED_SELECTIVE, Lenis REJECTED_BY_DESIGN).
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components.motion import render_motion_evaluation_card, get_motion_manifest

  manifest = get_motion_manifest()
  render_motion_evaluation_card()
  ```

---

### Component 20: Subtle Recognition-Result Transition Card (`motion.py`)
- **Source File:** [`SignBridgeAI/app/components/motion.py`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/app/components/motion.py)
- **Visual Reference:** [`docs/ui-references/motion/04-finished-motion-experience.png`](file:///c:/Users/shivam/SignBridgeAI-Workspace/SignBridgeAI/docs/ui-references/motion/04-finished-motion-experience.png)
- **Purpose:** Production-grade recognition result display showcasing subtle state transition motion without distracting UI churn.
- **Visual Design:**
  - `RECOGNITION RESULT` muted uppercase tracking header with `Confirmed` emerald badge (`#45D6A0`).
  - High-visibility sign title in Primary Cyan (`#38CFFF`).
  - Contextual subtext: `Illustrative result — actual model outputs only`.
  - Glowing horizontal progress bar (`sb-progress-bar-cyan`) with hardware-accelerated ease-out cubic-bezier transition (`0.35s`).
- **Function:**
  - `render_subtle_recognition_transition_card(label: str = "HELLO", confidence: float = 0.92, status: str = "Confirmed", subtext: str = "Illustrative result — actual model outputs only") -> None`
- **Usage Example:**
  ```python
  from SignBridgeAI.app.components.motion import render_subtle_recognition_transition_card

  render_subtle_recognition_transition_card(
      label="HELLO",
      confidence=0.94,
      status="Confirmed",
  )
  ```




