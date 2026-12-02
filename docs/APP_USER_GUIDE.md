# SignBridge AI — Application User Guide

**Application:** SignBridge AI Web Dashboard  
**Technology:** Streamlit, Streamlit-WebRTC, MediaPipe Tasks, PyTorch (CUDA RTX 4050)  
**Target Environment:** Windows 11 (64-bit) with Python 3.13 (`SignBridgeAI/.venv`)  

---

## 1. Quick Start: How to Launch the Application

1. Open your PowerShell terminal in the workspace root:
   ```powershell
   cd C:\Users\shivam\SignBridgeAI-Workspace
   ```
2. Activate the dedicated virtual environment:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\SignBridgeAI\.venv\Scripts\Activate.ps1
   ```
3. Launch the Streamlit application:
   ```powershell
   streamlit run SignBridgeAI/app/app.py
   ```
4. Streamlit will launch a local web server and automatically open your default browser at:
   ```text
   http://localhost:8501
   ```

---

## 2. Using Mode 1: Video File Upload (MP4 / MOV)

### Supported Formats & Constraints:
* **Formats:** `.mp4`, `.mov`
* **File Size:** Up to 50 MB
* **Expected Input:** **One isolated sign gesture per video clip**. The signer should start from a resting position, execute the sign, and return to rest.
* *Note:* Continuous, multi-sentence conversations are not supported in this pilot phase.

### Step-by-Step Upload Workflow:
1. In the sidebar, select **"📁 Upload Video Clip"**.
2. Drag and drop your video file into the upload box (or click **"Load Built-In Sample Test Video ('Hello')"** to test immediately with a dataset sample).
3. Inspect the video preview on the right.
4. Click the blue **"🚀 Recognize Sign"** button.
5. The system will:
   * Track MediaPipe upper body and hand joints at 15 FPS.
   * Normalize features to 108 dimensions and resample to 64 time steps.
   * Run neural inference on your RTX 4050 GPU (or CPU fallback).
   * Display the Top-1 sign, confidence percentage, Top-3 candidate ranking, telemetry, and dynamic attention weight distribution.

---

## 3. Using Mode 2: Live Webcam Recognition

### How to Start the Camera:
1. In the sidebar, select **"🎥 Live Webcam Stream"**.
2. Click the **"START"** button on the video panel.
3. Your browser will prompt you for camera permission. Click **Allow**.
4. Position yourself 1.0 to 1.5 meters from your camera, ensuring your shoulders, elbows, and both hands are clearly visible in the video frame.

### Real-Time Debouncing & Detection Behavior:
* **Buffering State:** When hands first enter the frame, the system buffers initial frames.
* **Waiting for Stable Sign:** If you make a quick or uncertain motion, the system displays *"Waiting for stable sign"*.
* **Confirmed State:** When you hold or perform an isolated gesture steadily for 3 consecutive inference intervals with confidence $\ge 65\%$, the sign is **Confirmed** with a green badge and appended to the **Confirmed Recognition History** timeline.
* **Duplicate Suppression:** Sustained holding of a sign will not flood your history. The sign stays marked as *"Held"*.
* **Re-Arming:** Returning your hands to a neutral resting position for ~10 frames resets the trigger, allowing you to sign the same word again.
* **Sentence Translation:** The bottom panel automatically assembles confirmed signs into a grammatically natural English sentence using our linguistic engine.
* **Clear History:** Click **"🗑️ Clear History"** to wipe the current transcript.

---

## 4. Current Recognition Limitations

* **Vocabulary:** 25 isolated sign classes from the INCLUDE dataset. Any sign outside these 25 words will be mapped to the closest candidate or rejected as uncertain.
* **Lighting & Occlusion:** Extreme backlighting or hands moving outside the camera viewport will prevent MediaPipe hand landmark tracking.
* **Single Signer Only:** The system is tuned for a single dominant signer in the frame.

---

## 5. Troubleshooting & FAQ

* **Q: The browser camera says "Waiting for connection..." indefinitely.**  
  *A:* Make sure no other application (e.g. Zoom, Teams, or an open OpenCV window) is currently using your webcam. Refresh the browser page (`Ctrl + F5`).
* **Q: Can I use this on another device or phone on my Wi-Fi?**  
  *A:* Modern browsers (Chrome, Edge, Safari) strictly block camera access over insecure HTTP on non-localhost addresses. To stream from another device on your network, Streamlit must be run behind HTTPS with SSL certificates.
* **Q: Why does the prediction flicker between two signs?**  
  *A:* Increase the **"Top-1 vs Top-2 Margin"** slider in the sidebar (e.g. to 0.25). This forces the model to reject ambiguous classifications where two classes have similar probabilities.
