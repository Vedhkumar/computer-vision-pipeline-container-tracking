#!/usr/bin/env python3
"""
Download YOLOv8 Model Weights
=============================
Downloads YOLOv8 model weights from Ultralytics to the models/ directory.
Supports multiple model sizes (n, s, m, l, x) for different
accuracy/speed trade-offs.

Usage:
    python scripts/download_model.py                  # downloads yolov8n.pt
    python scripts/download_model.py --size m         # downloads yolov8m.pt
    python scripts/download_model.py --size x --onnx  # downloads + exports ONNX
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def download_model(size: str = "n", export_onnx: bool = False) -> None:
    """Download YOLOv8 weights and optionally export to ONNX."""
    from ultralytics import YOLO

    model_name = f"yolov8{size}.pt"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    output_path = models_dir / model_name

    print(f"Downloading YOLOv8{size} to {output_path}...")
    model = YOLO(model_name)

    # The model is auto-downloaded by Ultralytics; copy to our models dir
    import shutil
    default_path = Path(model_name)
    if default_path.exists() and not output_path.exists():
        shutil.move(str(default_path), str(output_path))

    print(f"✓ Model saved: {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1e6:.1f} MB")

    if export_onnx:
        print("Exporting to ONNX format...")
        onnx_path = model.export(format="onnx")
        print(f"✓ ONNX model: {onnx_path}")


def main():
    parser = argparse.ArgumentParser(description="Download YOLOv8 model weights")
    parser.add_argument(
        "--size",
        type=str,
        default="n",
        choices=["n", "s", "m", "l", "x"],
        help="Model size: n(ano), s(mall), m(edium), l(arge), x(tra-large)",
    )
    parser.add_argument(
        "--onnx",
        action="store_true",
        help="Also export model to ONNX format",
    )
    args = parser.parse_args()

    download_model(size=args.size, export_onnx=args.onnx)


if __name__ == "__main__":
    main()
