"""Generate visual QA preview HTML for the Live Translate workspace."""

from pathlib import Path

_project_root = Path(__file__).resolve().parents[3]
_css_path = _project_root / "app" / "styles" / "midnight_signal.css"
_output_dir = _project_root / "docs" / "ui-redesign" / "live-translate"
_output_dir.mkdir(parents=True, exist_ok=True)

css_content = _css_path.read_text(encoding="utf-8")

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SignBridge AI — Live Translate Workspace Preview</title>
  <style>
    {css_content}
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
      max-width: 1440px;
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
    .split-layout {{
      display: grid;
      grid-template-columns: 1.35fr 0.95fr;
      gap: 24px;
      margin-bottom: 24px;
    }}
    @media (max-width: 1024px) {{
      .split-layout {{ grid-template-columns: 1fr; }}
      .sidebar-pane {{ width: 220px; }}
    }}
    @media (max-width: 768px) {{
      .shell-layout {{ flex-direction: column; }}
      .sidebar-pane {{ width: 100%; border-right: none; border-bottom: 1px solid var(--sb-border); }}
      .content-pane {{ padding: 16px; }}
    }}
  </style>
</head>
<body>
  <div class="shell-layout">
    <!-- Sidebar -->
    <aside class="sidebar-pane">
      <div>
        <div class="sb-brand-block">
          <div class="sb-brand-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38CFFF" stroke-width="2"><path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"/></svg>
            <span>SIGNBRIDGE AI</span>
          </div>
          <div class="sb-brand-sub">ISL Intelligence Studio</div>
        </div>
        <div class="sb-nav-section-title">WORKSPACE</div>
        <div class="nav-btn">   Overview</div>
        <div class="nav-btn nav-btn-active">●  Live Translate</div>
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
        <div style="color: #75839A; font-size: 10px;">Device: NVIDIA RTX 4050 (CUDA Active)</div>
      </div>
    </aside>

    <!-- Main Content -->
    <main class="content-pane">
      <!-- Header -->
      <header class="sb-shell-header">
        <div>
          <div class="sb-breadcrumb">WORKSPACE / Live Translate</div>
          <div class="sb-page-heading">Live Translate</div>
        </div>
        <div class="sb-header-meta">
          <div class="sb-telemetry-pill">
            <span style="display:inline-block; width:6px; height:6px; border-radius:50%; background-color:#45D6A0; margin-right:4px;"></span>
            <span style="color: #45D6A0; font-weight: 700;">ENGINE READY</span>
          </div>
          <div class="sb-telemetry-pill">
            <span style="color: #38CFFF;">⚡</span>
            <span>GPU: RTX 4050</span>
          </div>
        </div>
      </header>

      <div style="font-size: 13px; color: #9BAAC2; margin-bottom: 20px;">
        Real-time Indian Sign Language recognition workspace. Position your upper body and hands inside the camera frame
        to communicate using supported 25 isolated ISL gestures.
      </div>

      <!-- Split Layout -->
      <div class="split-layout">
        <!-- Left: Camera Panel -->
        <div class="sb-camera-panel">
          <div class="sb-camera-panel-header">
            <span style="display: flex; align-items: center; gap: 8px;">
              <span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background-color: #45D6A0;"></span>
              <strong style="color: #F5F7FC;">LIVE CAMERA</strong>
            </span>
            <span style="color: #38CFFF; font-family: monospace; font-size: 11px;">Signer Stream</span>
          </div>

          <!-- Video Viewport Mock -->
          <div style="background-color: #070B14; min-height: 400px; display: flex; flex-direction: column; align-items: center; justify-content: center; position: relative;">
            <div style="border: 1px dashed rgba(56, 207, 255, 0.4); border-radius: 8px; width: 80%; height: 80%; min-height: 320px; display: flex; flex-direction: column; align-items: center; justify-content: center; position: relative;">
              <div style="font-size: 12px; color: #38CFFF; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 8px;">
                MediaPipe Holistic Active HUD
              </div>
              <div style="font-size: 11px; color: #75839A; max-width: 320px; text-align: center;">
                54 Skeletal Joint Tracking • 108-D Coordinate Kinematics • BiLSTM Attention
              </div>
              <!-- Corner HUD reticles -->
              <div style="position: absolute; top: 12px; left: 12px; width: 16px; height: 16px; border-top: 2px solid #38CFFF; border-left: 2px solid #38CFFF;"></div>
              <div style="position: absolute; top: 12px; right: 12px; width: 16px; height: 16px; border-top: 2px solid #38CFFF; border-right: 2px solid #38CFFF;"></div>
              <div style="position: absolute; bottom: 12px; left: 12px; width: 16px; height: 16px; border-bottom: 2px solid #38CFFF; border-left: 2px solid #38CFFF;"></div>
              <div style="position: absolute; bottom: 12px; right: 12px; width: 16px; height: 16px; border-bottom: 2px solid #38CFFF; border-right: 2px solid #38CFFF;"></div>
            </div>
          </div>

          <div class="sb-camera-panel-footer">
            <span style="display: flex; align-items: center; gap: 6px;">
              <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background-color: #45D6A0;"></span>
              <span>Connected (30 FPS • MediaPipe Holistic)</span>
            </span>
            <span style="color: #38CFFF; font-family: monospace; font-size: 10px;">GPU: RTX 4050</span>
          </div>
        </div>

        <!-- Right: AI Recognition Panel -->
        <div>
          <!-- Debouncer Steps -->
          <div class="sb-debouncer-steps">
            <span class="sb-step-item">1. Collecting</span>
            <span class="sb-step-arrow">→</span>
            <span class="sb-step-item">2. Analysing</span>
            <span class="sb-step-arrow">→</span>
            <span class="sb-step-item">3. Stability</span>
            <span class="sb-step-arrow">→</span>
            <span class="sb-step-item sb-step-active">4. Confirmed</span>
          </div>

          <!-- Current Recognition Card -->
          <div class="sb-live-recognition-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
              <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #75839A;">
                Current Recognition
              </span>
              <span class="sb-badge sb-badge-success">
                <span class="sb-badge-dot"></span>
                Confirmed
              </span>
            </div>

            <div style="font-size: 34px; font-weight: 800; color: #45D6A0; letter-spacing: 0.02em; line-height: 1.1; margin: 4px 0 10px 0;">
              HELLO
            </div>

            <div style="margin-bottom: 14px;">
              <div style="display: flex; justify-content: space-between; font-size: 11px; color: #75839A; margin-bottom: 4px;">
                <span>RAW MODEL CONFIDENCE</span>
                <span style="font-weight: 700; color: #F5F7FC;">92.4%</span>
              </div>
              <div class="sb-progress-container" style="height: 6px; margin: 0 0 6px 0;">
                <div class="sb-progress-bar" style="width: 92.4%;"></div>
              </div>
            </div>

            <div style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #9BAAC2; margin: 14px 0 8px 0;">
              Top Predictions
            </div>

            <div class="sb-top-prediction-row">
              <span><strong style="color: #F5F7FC;">1. Hello</strong></span>
              <span style="font-family: monospace; font-size: 12px; color: #38CFFF;">92.4%</span>
            </div>
            <div class="sb-progress-container" style="height: 3px; margin: 2px 0 8px 0;">
              <div class="sb-progress-bar" style="width: 92.4%;"></div>
            </div>

            <div class="sb-top-prediction-row">
              <span><strong style="color: #F5F7FC;">2. Good</strong></span>
              <span style="font-family: monospace; font-size: 12px; color: #38CFFF;">4.8%</span>
            </div>
            <div class="sb-progress-container" style="height: 3px; margin: 2px 0 8px 0;">
              <div class="sb-progress-bar" style="width: 4.8%;"></div>
            </div>

            <div class="sb-top-prediction-row">
              <span><strong style="color: #F5F7FC;">3. Thank you</strong></span>
              <span style="font-family: monospace; font-size: 12px; color: #38CFFF;">1.6%</span>
            </div>
            <div class="sb-progress-container" style="height: 3px; margin: 2px 0 8px 0;">
              <div class="sb-progress-bar" style="width: 1.6%;"></div>
            </div>
          </div>

          <!-- Sentence Builder Card -->
          <div class="sb-sentence-builder-card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
              <span style="font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #38CFFF;">
                Sentence Builder
              </span>
              <span class="sb-badge sb-badge-indigo">2 Gestures</span>
            </div>
            <div style="font-size: 16px; font-weight: 600; color: #F5F7FC; line-height: 1.4; margin-bottom: 8px;">
              "Hello! Thank you."
            </div>
            <div style="font-size: 11px; color: #9BAAC2;">
              Gloss Sequence: <span style="font-family: monospace; color: #38CFFF;">Hello → Thank you</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Bottom: Recent Recognitions Timeline -->
      <div class="sb-timeline-container">
        <div class="sb-timeline-header">
          <div>
            <div class="sb-section-title" style="font-size: 16px; margin: 0;">Recent Recognitions</div>
            <div style="font-size: 11px; color: #75839A; margin-top: 2px;">
              Recognition timeline • Actual results only. Powered by PyTorch BiLSTM and MediaPipe Holistic.
            </div>
          </div>
        </div>

        <table class="sb-table">
          <thead>
            <tr>
              <th>Timestamp</th>
              <th>Confirmed Sign</th>
              <th>Model Score</th>
              <th>Input Source</th>
              <th>English Translation</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>14:32:05</td>
              <td><strong style="color: #45D6A0;">Hello</strong></td>
              <td>92.4%</td>
              <td>Live Webcam</td>
              <td>"Hello!"</td>
            </tr>
            <tr>
              <td>14:31:58</td>
              <td><strong style="color: #45D6A0;">Thank you</strong></td>
              <td>95.1%</td>
              <td>Live Webcam</td>
              <td>"Thank you."</td>
            </tr>
          </tbody>
        </table>
      </div>
    </main>
  </div>
</body>
</html>
"""

out_file = _output_dir / "preview.html"
out_file.write_text(html_content, encoding="utf-8")
print(f"Generated Live Translate preview: {out_file}")
