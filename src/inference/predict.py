"""SignBridge AI — Real-Time Inference & Video Demonstration Pipeline.

Runs isolated ISL gesture recognition on a live webcam feed or a pre-recorded video file.
Overlays skeletal landmarks, predicted sign label, confidence bars, and top-3 candidates.

Usage:
    # Test on a pre-recorded video file:
    python SignBridgeAI/src/inference/predict.py --source "SignBridgeAI/datasets/raw/Greetings/48. Hello/MVI_5264.MOV"

    # Test live on laptop webcam:
    python SignBridgeAI/src/inference/predict.py --source 0

    # Save output to an annotated video file:
    python SignBridgeAI/src/inference/predict.py --source input.mp4 --save-out output.mp4
"""

import argparse
from collections import deque
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

# Ensure project root is in sys.path
_this_dir = Path(__file__).resolve().parent
_project_root = _this_dir.parent.parent
_workspace_root = _project_root.parent
for _p in [str(_this_dir), str(_project_root), str(_workspace_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from SignBridgeAI.src.features.landmarks import LandmarkExtractor
    from SignBridgeAI.src.features.processor import FEATURE_DIM, build_frame_features, resample_sequence
    from SignBridgeAI.src.models import build_model
except ImportError:
    from ..features.landmarks import LandmarkExtractor
    from ..features.processor import FEATURE_DIM, build_frame_features, resample_sequence
    from ..models import build_model


class RealTimeSignRecognizer:
    """End-to-end real-time sign recognition engine."""

    def __init__(
        self,
        checkpoint_path: Path,
        config_path: Path,
        confidence_thresh: float = 0.65,
        window_size: int = 40,
        seq_len: int = 64,
        device: Optional[str] = None,
    ):
        self.confidence_thresh = confidence_thresh
        self.window_size = window_size
        self.seq_len = seq_len

        # Select hardware device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load configuration
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        # Build class label mappings
        self.class_map: Dict[int, str] = {
            s["id"]: s["label"] for s in self.cfg.get("signs", [])
        }
        self.gloss_map: Dict[int, str] = {
            s["id"]: s.get("gloss", s["label"].upper()) for s in self.cfg.get("signs", [])
        }
        self.num_classes = len(self.class_map)

        # Load PyTorch model
        self.model = build_model(self.cfg).to(self.device)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        # Initialize MediaPipe feature extractor (lazily loaded on first use)
        self._model_dir = _project_root / "models" / "mediapipe"
        self._extractor: Optional[LandmarkExtractor] = None

    @property
    def extractor(self) -> LandmarkExtractor:
        """Lazily initialize LandmarkExtractor on first demand."""
        if self._extractor is None:
            self._extractor = LandmarkExtractor(model_dir=self._model_dir)
        return self._extractor

        # Sliding window buffer of extracted 108-D frame features
        self.feature_buffer: deque = deque(maxlen=window_size)

        # Prediction state
        self.current_prediction: Optional[str] = None
        self.current_confidence: float = 0.0
        self.top3_predictions: List[Tuple[str, float]] = []

    def process_frame(
        self, frame: np.ndarray, timestamp_ms: int
    ) -> Tuple[Optional[str], float, List[Tuple[str, float]]]:
        """Process a single frame: extracts landmarks, updates buffer, and predicts."""
        feat = self.extractor.extract_features(frame, timestamp_ms)
        self.feature_buffer.append(feat)

        # Predict when buffer has enough temporal context
        if len(self.feature_buffer) >= max(15, self.window_size // 2):
            raw_seq = np.stack(list(self.feature_buffer)).astype(np.float32)
            resampled = resample_sequence(raw_seq, target_len=self.seq_len)

            tensor_in = torch.from_numpy(resampled).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits, attn = self.model(tensor_in, return_attention=True)
                probs = F.softmax(logits, dim=-1).squeeze(0)

            top_prob, top_idx = torch.max(probs, dim=-1)
            top_prob_val = float(top_prob.item())
            top_idx_val = int(top_idx.item())

            # Top-3 predictions
            topk_probs, topk_indices = torch.topk(probs, min(3, self.num_classes))
            self.top3_predictions = [
                (self.class_map.get(int(i), f"Class {i}"), float(p))
                for p, i in zip(topk_probs, topk_indices)
            ]

            if top_prob_val >= self.confidence_thresh:
                self.current_prediction = self.class_map.get(top_idx_val, "Unknown")
                self.current_confidence = top_prob_val
            else:
                self.current_prediction = "Detecting..."
                self.current_confidence = top_prob_val

        return self.current_prediction, self.current_confidence, self.top3_predictions

    def draw_hud(
        self,
        frame: np.ndarray,
        pred_label: Optional[str],
        confidence: float,
        top3: List[Tuple[str, float]],
        fps: float,
        status: Optional[str] = None,
    ) -> np.ndarray:
        """Render a stylized, professional HUD overlay onto the frame."""
        h, w = frame.shape[:2]
        canvas = frame.copy()

        # Top Banner Overlay (Dark translucent background)
        banner_h = 110
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 25), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

        # Header Title
        cv2.putText(
            canvas,
            "SignBridge AI — Real-Time ISL Recognizer",
            (20, 30),
            cv2.FONT_HERSHEY_DUPLEX,
            0.75,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        # Display FPS
        fps_text = f"FPS: {fps:.1f} | Device: {self.device.type.upper()}"
        cv2.putText(
            canvas,
            fps_text,
            (w - 280, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        # Predicted Sign text & synchronized status
        pred_str = pred_label if pred_label else "Waiting for motion..."

        if status == "Confirmed" or (status and status.startswith("Held")):
            prefix = "[CONFIRMED]"
            text_color = (50, 220, 100)  # Green
        elif status and status.startswith("Stabilizing"):
            prefix = f"[{status.upper()}]"
            text_color = (255, 207, 56)  # Cyan
        elif confidence < self.confidence_thresh and pred_label and pred_label != "Waiting for motion...":
            prefix = "[UNCERTAIN]"
            text_color = (0, 180, 255)  # Amber
        elif not pred_label or pred_label == "Waiting for motion...":
            prefix = "[STANDBY]"
            text_color = (180, 180, 180)  # Gray
        else:
            prefix = "[COLLECTING]"
            text_color = (180, 180, 180)

        cv2.putText(
            canvas,
            f"{prefix} {pred_str}",
            (20, 75),
            cv2.FONT_HERSHEY_DUPLEX,
            0.92,
            text_color,
            2,
            cv2.LINE_AA,
        )

        # Confidence Bar
        bar_x = w - 300
        bar_y = 60
        bar_w = 200
        bar_h = 16
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)
        fill_w = int(bar_w * np.clip(confidence, 0.0, 1.0))
        cv2.rectangle(
            canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), text_color, -1
        )
        cv2.putText(
            canvas,
            f"{confidence * 100:.1f}%",
            (bar_x + bar_w + 12, bar_y + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            text_color,
            1,
            cv2.LINE_AA,
        )

        # Top-3 predictions banner at bottom
        if top3:
            bot_overlay = canvas.copy()
            cv2.rectangle(bot_overlay, (0, h - 35), (w, h), (15, 15, 20), -1)
            cv2.addWeighted(bot_overlay, 0.75, canvas, 0.25, 0, canvas)
            top3_str = "  |  ".join(
                [f"{i+1}. {lbl} ({prob*100:.1f}%)" for i, (lbl, prob) in enumerate(top3)]
            )
            cv2.putText(
                canvas,
                f"Top Candidates: {top3_str}",
                (20, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )

        return canvas

    def close(self):
        """Release MediaPipe resources."""
        if hasattr(self, "_extractor") and self._extractor is not None:
            try:
                self._extractor.close()
            except Exception:
                pass
            self._extractor = None


def process_video_file(
    video_path: Path,
    recognizer: RealTimeSignRecognizer,
    target_fps: float = 15.0,
    progress_callback=None,
) -> Dict[str, Any]:
    """Process an isolated sign video file end-to-end using the canonical pipeline.

    Guarantees exact numerical and feature parity with live webcam frame extraction.
    """
    v_path = Path(video_path)
    if not v_path.exists():
        raise FileNotFoundError(f"Video file not found: {v_path}")

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not decode video file: {v_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
    duration_sec = total_frames / src_fps if src_fps > 0 else 0.0

    frame_step = 1.0 if not target_fps or target_fps >= src_fps else src_fps / target_fps
    features_list = []
    current_index = 0
    next_sample = 0.0
    key_frame = None

    t_start = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if current_index >= next_sample:
                next_sample += frame_step
                timestamp_ms = int(current_index * 1000.0 / src_fps)
                feat = recognizer.extractor.extract_features(frame, timestamp_ms)
                features_list.append(feat)

                if key_frame is None and len(features_list) == 10:
                    key_frame = frame.copy()

                if progress_callback and total_frames > 0:
                    progress_callback(min(0.95, current_index / float(total_frames)))

            current_index += 1
    finally:
        cap.release()

    if not features_list:
        raise ValueError("No readable video frames could be extracted.")

    # Stack and resample to exactly (64, 108)
    raw_seq = np.stack(features_list).astype(np.float32)
    resampled_seq = resample_sequence(raw_seq, target_len=recognizer.seq_len)

    # Tensor inference
    tensor_in = torch.from_numpy(resampled_seq).unsqueeze(0).to(recognizer.device)
    with torch.inference_mode():
        logits, attn = recognizer.model(tensor_in, return_attention=True)
        probs = F.softmax(logits, dim=-1).squeeze(0)

    top_prob, top_idx = torch.max(probs, dim=-1)
    top1_label = recognizer.class_map.get(int(top_idx.item()), "Unknown")
    top1_conf = float(top_prob.item())

    topk_probs, topk_indices = torch.topk(probs, min(3, recognizer.num_classes))
    top3 = [
        (recognizer.class_map.get(int(i), f"Class {i}"), float(p))
        for p, i in zip(topk_probs, topk_indices)
    ]

    attn_np = attn.squeeze().cpu().numpy() if attn is not None else None
    latency_ms = (time.time() - t_start) * 1000.0

    if progress_callback:
        progress_callback(1.0)

    return {
        "label": top1_label,
        "confidence": top1_conf,
        "top3": top3,
        "total_frames": total_frames,
        "extracted_features_count": len(features_list),
        "src_fps": src_fps,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
        "latency_ms": latency_ms,
        "attention_weights": attn_np,
        "preview_frame": key_frame,
        "feature_tensor_shape": list(resampled_seq.shape),
    }


def run_inference(
    source: str,
    checkpoint_path: Path,
    config_path: Path,
    confidence_thresh: float = 0.65,
    save_out: Optional[Path] = None,
    no_gui: bool = False,
):
    """Run real-time inference loop on source."""
    is_webcam = source.isdigit()
    cap_src = int(source) if is_webcam else str(source)

    print("=" * 65)
    print("       SignBridge AI — Live Inference Stream")
    print("=" * 65)
    print(f"Source:       {source} ({'Webcam' if is_webcam else 'Video File'})")
    print(f"Checkpoint:   {checkpoint_path}")
    print(f"Confidence:   Threshold = {confidence_thresh:.0%}")
    print("=" * 65)

    recognizer = RealTimeSignRecognizer(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        confidence_thresh=confidence_thresh,
    )

    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0

    writer = None
    if save_out:
        save_out.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_out), fourcc, src_fps, (src_w, src_h))
        print(f"Saving output video to: {save_out}")

    print("\nPress 'q' or 'ESC' on the video window to stop inference.\n")

    frame_count = 0
    fps = 0.0
    t0 = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            timestamp_ms = int(frame_count * 1000.0 / src_fps)

            pred_label, conf, top3 = recognizer.process_frame(frame, timestamp_ms)

            # Compute smoothed FPS
            if frame_count % 10 == 0:
                dt = time.time() - t0
                fps = 10.0 / dt if dt > 0 else 0.0
                t0 = time.time()

            annotated = recognizer.draw_hud(frame, pred_label, conf, top3, fps)

            if writer:
                writer.write(annotated)

            if not no_gui:
                cv2.imshow("SignBridge AI — Real-Time ISL Recognizer", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    print("Exit key pressed.")
                    break
            else:
                # In headless / test mode, print periodic updates
                if frame_count % 15 == 0:
                    lbl_str = pred_label if pred_label is not None else "Buffering..."
                    print(f"Frame {frame_count:04d} | Sign: {lbl_str:<15} | Conf: {conf*100:5.1f}%")

    finally:
        cap.release()
        if writer:
            writer.release()
        recognizer.close()
        cv2.destroyAllWindows()

    print(f"\nInference completed: {frame_count} frames processed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam device index (e.g. 0) or path to video file (.MOV, .mp4)",
    )
    parser.add_argument(
        "--checkpoint",
        default="SignBridgeAI/checkpoints/best.pt",
        help="Path to trained model checkpoint .pt",
    )
    parser.add_argument(
        "--config",
        default="SignBridgeAI/configs/pilot25.yaml",
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--confidence-thresh",
        type=float,
        default=0.65,
        help="Confidence threshold for sign detection",
    )
    parser.add_argument(
        "--save-out",
        default=None,
        help="Optional path to save annotated output video (.mp4)",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run in headless mode without opening GUI window (for testing)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent.parent

    def resolve(p_str: str) -> Path:
        p = Path(p_str)
        if p.is_absolute():
            return p
        if (Path.cwd() / p).exists():
            return (Path.cwd() / p).resolve()
        return (project_root / p).resolve()

    ckpt = resolve(args.checkpoint)
    cfg = resolve(args.config)
    save_out = resolve(args.save_out) if args.save_out else None

    run_inference(
        source=args.source,
        checkpoint_path=ckpt,
        config_path=cfg,
        confidence_thresh=args.confidence_thresh,
        save_out=save_out,
        no_gui=args.no_gui,
    )


if __name__ == "__main__":
    main()
