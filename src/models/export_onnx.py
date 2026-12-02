"""SignBridge AI — ONNX Model Exporter.

Exports trained PyTorch BiLSTM + Attention checkpoints into ONNX format
for lightweight production inference and edge deployment.

Usage:
    python SignBridgeAI/src/models/export_onnx.py --checkpoint SignBridgeAI/checkpoints/best.pt
"""

import argparse
from pathlib import Path
import sys
import torch
import yaml

_this_dir = Path(__file__).resolve().parent
_project_root = _this_dir.parent.parent
_workspace_root = _project_root.parent
for _p in [str(_this_dir), str(_project_root), str(_workspace_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from SignBridgeAI.src.models import build_model


class ONNXModelWrapper(torch.nn.Module):
    """Wraps model to return pure logits for standard ONNX runtimes."""

    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.base_model(x, return_attention=False)
        return logits


def export_to_onnx(
    checkpoint_path: Path,
    config_path: Path,
    output_path: Path,
    opset_version: int = 17,
):
    """Export trained model checkpoint to ONNX."""
    print("=" * 65)
    print("       SignBridge AI — ONNX Model Exporter")
    print("=" * 65)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Config:     {config_path}")
    print(f"Output:     {output_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model = build_model(cfg)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapped = ONNXModelWrapper(model)
    dummy_input = torch.randn(1, 64, 108, dtype=torch.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        torch.onnx.export(
            wrapped,
            dummy_input,
            str(output_path),
            input_names=["landmark_sequence"],
            output_names=["logits"],
            dynamic_axes={
                "landmark_sequence": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
            opset_version=opset_version,
        )
        file_size_mb = output_path.stat().st_size / (1024**2)
        print(f"\n[Success] ONNX model exported: {output_path} ({file_size_mb:.2f} MB)")
    except Exception as e:
        print(f"\n[Note] ONNX export requires 'pip install onnx'. Error: {e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="SignBridgeAI/checkpoints/best.pt",
        help="Path to trained .pt checkpoint",
    )
    parser.add_argument(
        "--config",
        default="SignBridgeAI/configs/pilot25.yaml",
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--output",
        default="SignBridgeAI/checkpoints/bilstm_model.onnx",
        help="Path for exported .onnx model",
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

    export_to_onnx(
        checkpoint_path=resolve(args.checkpoint),
        config_path=resolve(args.config),
        output_path=resolve(args.output),
    )


if __name__ == "__main__":
    main()
