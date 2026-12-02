"""Script to generate visual QA preview HTML and capture high-resolution screenshots.

Renders the full Midnight Signal Application Shell and Overview Page across
the 5 required responsive viewports:
1. 1920 x 1080 (Full HD Desktop)
2. 1440 x 900 (Standard Laptop)
3. 1366 x 768 (Compact Screen)
4. 768 x 1024 (Tablet)
5. 390 x 844 (Mobile)
"""

from pathlib import Path
import subprocess
import sys

_curr_dir = Path(__file__).resolve().parent
_project_root = _curr_dir.parent.parent
_css_path = _project_root / "app" / "styles" / "midnight_signal.css"
_output_dir = _project_root / "docs" / "ui-redesign" / "overview"
_output_dir.mkdir(parents=True, exist_ok=True)

# Add project root to sys.path
sys.path.insert(0, str(_project_root.parent))

from SignBridgeAI.app.components.visuals import render_kinematic_visual_svg
from SignBridgeAI.app.components.icons import get_lucide_svg

css_content = _css_path.read_text(encoding="utf-8")

kinematic_svg = render_kinematic_visual_svg()
spark_svg = get_lucide_svg("sparkles", size=14, color="#38CFFF")
video_svg = get_lucide_svg("video", size=20, color="#38CFFF")
upload_svg = get_lucide_svg("upload", size=20, color="#7167FF")
check_svg = get_lucide_svg("check-circle", size=14, color="#45D6A0")
clock_svg = get_lucide_svg("activity", size=14, color="#75839A")
cpu_svg = get_lucide_svg("cpu", size=13, color="#38CFFF")
history_svg = get_lucide_svg("history", size=28, color="#75839A")

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SignBridge AI — Midnight Signal Overview</title>
  <style>
    {css_content}
    
    /* Standalone Container Harness to match Streamlit layout */
    body {{
      margin: 0;
      padding: 0;
      background-color: var(--sb-canvas);
      display: flex;
      min-height: 100vh;
      color: var(--sb-text-primary);
    }}
    .shell-layout {{
      display: flex;
      width: 100%;
    }}
    .sidebar-pane {{
      width: 250px;
      flex-shrink: 0;
      background-color: var(--sb-sidebar);
      border-right: 1px solid var(--sb-border);
      padding: 24px 16px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }}
    .content-pane {{
      flex-grow: 1;
      padding: 24px 36px 48px 36px;
      max-width: 1400px;
      margin: 0 auto;
    }}
    .nav-btn {{
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 14px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 500;
      margin-bottom: 4px;
      text-decoration: none;
      color: var(--sb-text-secondary);
      border: 1px solid transparent;
      cursor: pointer;
    }}
    .nav-btn-active {{
      background-color: var(--sb-primary);
      color: #070B14;
      font-weight: 700;
    }}
    .btn-primary {{
      background-color: var(--sb-primary);
      color: #070B14;
      font-weight: 700;
      border: none;
      border-radius: 8px;
      padding: 10px 20px;
      font-size: 13px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
    }}
    .btn-secondary {{
      background-color: var(--sb-surface);
      color: var(--sb-text-primary);
      border: 1px solid var(--sb-border);
      border-radius: 8px;
      padding: 10px 20px;
      font-size: 13px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
    }}
    .grid-4 {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 16px;
      margin-bottom: 24px;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 20px;
      margin-bottom: 24px;
    }}
    .grid-3 {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 20px;
      margin-bottom: 24px;
    }}
    @media (max-width: 1024px) {{
      .grid-4 {{ grid-template-columns: repeat(2, 1fr); }}
      .grid-3 {{ grid-template-columns: 1fr; }}
      .sidebar-pane {{ width: 220px; }}
    }}
    @media (max-width: 768px) {{
      .shell-layout {{ flex-direction: column; }}
      .sidebar-pane {{ width: 100%; border-right: none; border-bottom: 1px solid var(--sb-border); box-sizing: border-box; }}
      .content-pane {{ padding: 16px; }}
      .grid-2 {{ grid-template-columns: 1fr; }}
      .grid-4 {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="shell-layout">
    <!-- Midnight Signal Sidebar -->
    <aside class="sidebar-pane">
      <div>
        <div class="sb-brand-block">
          <div class="sb-brand-title">
            {spark_svg}
            <span>SIGNBRIDGE AI</span>
          </div>
          <div class="sb-brand-sub">ISL Intelligence Studio</div>
        </div>

        <div class="sb-nav-section-title">WORKSPACE</div>
        <div class="nav-btn nav-btn-active">●  Overview</div>
        <div class="nav-btn">   Live Translate</div>
        <div class="nav-btn">   Upload Video</div>

        <div class="sb-nav-section-title">INSIGHTS</div>
        <div class="nav-btn">   Recognition History</div>
        <div class="nav-btn">   Model Evaluation</div>

        <div class="sb-nav-section-title">PREFERENCES</div>
        <div class="nav-btn">   Settings</div>
      </div>

      <div class="sb-sidebar-footer">
        <div style="display: flex; align-items: center; color: #F5F7FC; font-weight: 600;">
          <span style="display:inline-block; width:6px; height:6px; border-radius:50%; background-color:#45D6A0; margin-right:6px;"></span>
          ENGINE READY (25 Classes)
        </div>
        <div style="color: #75839A; font-size: 10px;">
          Device: NVIDIA RTX 4050 (CUDA Active)
        </div>
        <div style="display: flex; justify-content: space-between; margin-top: 4px; font-size: 10px; color: #75839A;">
          <span>SignBridge AI v1.0.0</span>
          <span style="color: #38CFFF;">Documentation</span>
        </div>
      </div>
    </aside>

    <!-- Main Content Pane -->
    <main class="content-pane">
      <!-- Top Header -->
      <header class="sb-shell-header">
        <div>
          <div class="sb-breadcrumb">WORKSPACE / Overview</div>
          <div class="sb-page-heading">Overview</div>
        </div>
        <div class="sb-header-meta">
          <div class="sb-telemetry-pill">
            <span style="display:inline-block; width:6px; height:6px; border-radius:50%; background-color:#45D6A0; margin-right:4px;"></span>
            <span style="color: #45D6A0; font-weight: 700;">ENGINE READY</span>
          </div>
          <div class="sb-telemetry-pill">
            {cpu_svg}
            <span>GPU: RTX 4050</span>
          </div>
        </div>
      </header>

      <!-- Section 1 & 2: Hero Section -->
      <section class="sb-hero-container">
        <div>
          <div class="sb-hero-eyebrow">
            {spark_svg}
            <span>Indian Sign Language Intelligence Studio</span>
          </div>
          <div class="sb-hero-headline">
            Understand.<br />
            Recognize.<br />
            Communicate.
          </div>
          <div class="sb-hero-subtext">
            An intelligent workspace for Indian Sign Language recognition, helping bridge communication barriers through real-time computer vision and deep learning.
          </div>
          <div class="sb-hero-actions">
            <button class="btn-primary" style="height: 44px; padding: 0 24px; font-size: 14px;">
              Start Live Translation
            </button>
            <button class="btn-secondary" style="height: 44px; padding: 0 24px; font-size: 14px;">
              Upload a Video
            </button>
          </div>
        </div>
        <div>
          {kinematic_svg}
        </div>
      </section>

      <!-- Section 3: Start Your Workspace -->
      <section style="margin-bottom: 32px;">
        <div class="sb-section-title">Start Your Workspace</div>
        <div class="sb-section-subtitle">Choose an operational mode to begin recognizing Indian Sign Language gestures.</div>

        <div class="grid-2">
          <div class="sb-workspace-card">
            <div>
              <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                <div class="sb-workspace-card-icon" style="background-color: rgba(56, 207, 255, 0.12);">
                  {video_svg}
                </div>
                <span class="sb-badge sb-badge-cyan"><span class="sb-badge-dot"></span> Live 30 FPS Stream</span>
              </div>
              <div class="sb-workspace-card-title">Live Translate</div>
              <div class="sb-workspace-card-desc">
                Recognise supported isolated ISL gestures in real-time using your webcam feed. Features MediaPipe joint tracking, HUD overlays, and temporal debouncing.
              </div>
            </div>
            <button class="btn-primary" style="width: 100%; margin-top: 12px;">Open Live Translate →</button>
          </div>

          <div class="sb-workspace-card">
            <div>
              <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                <div class="sb-workspace-card-icon" style="background-color: rgba(113, 103, 255, 0.12);">
                  {upload_svg}
                </div>
                <span class="sb-badge sb-badge-indigo"><span class="sb-badge-dot"></span> MP4 / MOV Analysis</span>
              </div>
              <div class="sb-workspace-card-title">Upload Video</div>
              <div class="sb-workspace-card-desc">
                Upload pre-recorded isolated sign clips to extract skeletal kinematics, classify gestures with BiLSTM, and visualize 64-frame temporal attention.
              </div>
            </div>
            <button class="btn-secondary" style="width: 100%; margin-top: 12px;">Analyse a Video →</button>
          </div>
        </div>
      </section>

      <!-- Section 4: System Status -->
      <section style="margin-bottom: 32px;">
        <div class="sb-section-title">System Overview</div>
        <div class="sb-section-subtitle">Truthful operational status derived directly from live physical runtime services and hardware.</div>

        <div class="grid-4">
          <div class="sb-metric-card">
            <div class="sb-metric-label">{check_svg} <span>Neural Engine Status</span></div>
            <div class="sb-metric-value" style="color: #45D6A0;">ENGINE READY</div>
            <div class="sb-metric-subtext">25 Verified Classes (best.pt)</div>
          </div>
          <div class="sb-metric-card">
            <div class="sb-metric-label">{cpu_svg} <span>Processing Device</span></div>
            <div class="sb-metric-value" style="color: #45D6A0;">GPU: RTX 4050</div>
            <div class="sb-metric-subtext">NVIDIA RTX 4050 (CUDA Active)</div>
          </div>
          <div class="sb-metric-card">
            <div class="sb-metric-label"><span>Model Parameters</span></div>
            <div class="sb-metric-value" style="color: #38CFFF;">2,530,801</div>
            <div class="sb-metric-subtext">BiLSTM + Bahdanau Attention</div>
          </div>
          <div class="sb-metric-card">
            <div class="sb-metric-label">{clock_svg} <span>Inference Pipeline</span></div>
            <div class="sb-metric-value" style="color: #45D6A0;">30 FPS Native</div>
            <div class="sb-metric-subtext">MediaPipe 54 Joints (108-D)</div>
          </div>
        </div>
      </section>

      <!-- Section 5: Verified Performance -->
      <section style="margin-bottom: 32px;">
        <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 2px;">
          <div class="sb-section-title">Verified Evaluation Benchmarks</div>
          <span class="sb-badge sb-badge-success"><span class="sb-badge-dot"></span> OFFLINE HELD-OUT TEST PERFORMANCE</span>
        </div>
        <div class="sb-section-subtitle">
          Empirically verified evaluation on the INCLUDE dataset held-out test split (95 videos across 25 isolated sign classes).
        </div>

        <div class="grid-4">
          <div class="sb-metric-card">
            <div class="sb-metric-label"><span>Top-1 Test Accuracy</span></div>
            <div class="sb-metric-value" style="color: #45D6A0;">93.68%</div>
            <div class="sb-metric-subtext">89 / 95 Correct Held-Out Videos</div>
          </div>
          <div class="sb-metric-card">
            <div class="sb-metric-label"><span>Top-3 Test Accuracy</span></div>
            <div class="sb-metric-value" style="color: #38CFFF;">98.95%</div>
            <div class="sb-metric-subtext">94 / 95 Candidate Coverage</div>
          </div>
          <div class="sb-metric-card">
            <div class="sb-metric-label"><span>Balanced Precision</span></div>
            <div class="sb-metric-value">0.95</div>
            <div class="sb-metric-subtext">Macro Average Across 25 Classes</div>
          </div>
          <div class="sb-metric-card">
            <div class="sb-metric-label"><span>Macro F1-Score</span></div>
            <div class="sb-metric-value">0.93</div>
            <div class="sb-metric-subtext">Harmonic Mean (Precision / Recall)</div>
          </div>
        </div>
      </section>

      <!-- Section 6: Capabilities Roadmap -->
      <section style="margin-bottom: 32px;">
        <div class="sb-section-title">SignBridge Capabilities</div>
        <div class="sb-section-subtitle">Transparent breakdown of currently operational AI features versus roadmap milestones in development.</div>

        <div class="grid-3">
          <div class="sb-capability-card">
            <div class="sb-capability-header">
              <span class="sb-capability-title">Currently Operational</span>
              <span class="sb-badge sb-badge-success"><span class="sb-badge-dot"></span> AVAILABLE</span>
            </div>
            <div class="sb-capability-item"><span class="sb-capability-name">{check_svg} Isolated ISL Word Recognition (25 Classes)</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{check_svg} Pre-recorded Video File Processing (.mp4/.mov)</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{check_svg} Live Webcam Stream Recognition with Debouncing</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{check_svg} 54-Joint MediaPipe Landmark HUD Visualization</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{check_svg} Session History Logging & CSV Data Export</span></div>
          </div>

          <div class="sb-capability-card">
            <div class="sb-capability-header">
              <span class="sb-capability-title">In Development</span>
              <span class="sb-badge sb-badge-cyan"><span class="sb-badge-dot"></span> IN DEVELOPMENT</span>
            </div>
            <div class="sb-capability-item"><span class="sb-capability-name">{spark_svg} English Alphabet A–Z Fingerspelling</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{spark_svg} Continuous Fingerspelling & Word Assembly</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{spark_svg} Continuous Sign Boundary Segmentation</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{spark_svg} Continuous Gloss Sequence Decoding</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{spark_svg} Contextual English Sentence Translation</span></div>
          </div>

          <div class="sb-capability-card">
            <div class="sb-capability-header">
              <span class="sb-capability-title">Future Milestones</span>
              <span class="sb-badge sb-badge-indigo">PLANNED</span>
            </div>
            <div class="sb-capability-item"><span class="sb-capability-name">{clock_svg} Text-to-Speech (TTS) Voice Synthesis</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{clock_svg} Two-Way Speech-to-Sign Animation</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{clock_svg} Custom User Sign Vocabulary Enrollment</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{clock_svg} Novel Signer Domain Calibration Pipeline</span></div>
            <div class="sb-capability-item"><span class="sb-capability-name">{clock_svg} Multi-Region ISL Dialect Adaptations</span></div>
          </div>
        </div>
      </section>

      <!-- Section 7: Recent Activity -->
      <section style="margin-bottom: 32px;">
        <div class="sb-section-title">Recent Activity</div>
        <div class="sb-section-subtitle">Confirmed gestures recorded during the current application session.</div>

        <div class="sb-empty-state">
          <div style="display: inline-flex; justify-content: center; align-items: center; width: 56px; height: 56px; border-radius: 50%; background: #1B2740; margin-bottom: 8px;">
            {history_svg}
          </div>
          <div class="sb-empty-title">No Recent Activity</div>
          <div class="sb-empty-desc">No gestures have been confirmed yet in this session. Start a live camera stream or upload a video clip to see recognition records here.</div>
        </div>
      </section>

      <!-- Section 8: Page Footer -->
      <footer class="sb-overview-footer">
        <div>
          <strong style="color: #F5F7FC;">SIGNBRIDGE AI</strong>
          <span style="margin: 0 8px; color: #26334C;">|</span>
          <span>Indian Sign Language Recognition & Translation Studio</span>
        </div>
        <div style="display: flex; gap: 16px;">
          <span>v1.0.0</span>
          <span style="color: #26334C;">•</span>
          <span style="color: #38CFFF;">PyTorch BiLSTM</span>
          <span style="color: #26334C;">•</span>
          <span>MediaPipe Holistic</span>
        </div>
      </footer>
    </main>
  </div>
</body>
</html>
"""

preview_html_path = _output_dir / "preview.html"
preview_html_path.write_text(html_content, encoding="utf-8")
print(f"Generated preview HTML: {preview_html_path}")

# Capture screenshots across 5 viewports using headless Chrome or Edge
browser_exe = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"
if not Path(browser_exe).exists():
    browser_exe = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"

viewports = [
    ("1920,1080", "overview_1920x1080_desktop.png"),
    ("1440,900", "overview_1440x900_laptop.png"),
    ("1366,768", "overview_1366x768_small_screen.png"),
    ("768,1024", "overview_768px_tablet.png"),
    ("390,844", "overview_390px_mobile.png"),
]

for dim, filename in viewports:
    out_file = _output_dir / filename
    w, h = dim.split(",")
    cmd = [
        browser_exe,
        "--headless=new",
        "--disable-gpu",
        f"--window-size={w},{h}",
        "--hide-scrollbars",
        f"--screenshot={str(out_file)}",
        f"file:///{str(preview_html_path).replace(chr(92), '/')}",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=15)
        if out_file.exists():
            print(f"Captured {filename} ({dim}) - {out_file.stat().st_size} bytes")
        else:
            print(f"Failed to capture {filename}: {res.stderr.decode('utf-8', errors='ignore')}")
    except Exception as ex:
        print(f"Error capturing {filename}: {ex}")
