"""Export yolov8n-pose once to ONNX (FP32) and Core ML .mlpackage (FP16), both 640x640, no NMS."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ONNX_NAME = "yolov8n-pose.onnx"
COREML_NAME = "yolov8n-pose.mlpackage"
INSTALL_HINT = "ultralytics is not installed; run: pip install ultralytics"


def _import_yolo() -> type:
    from ultralytics import YOLO

    return YOLO


def export_models(weights: Path, out_dir: Path, imgsz: int = 640) -> tuple[Path, Path]:
    yolo = _import_yolo()
    model = yolo(str(weights))
    onnx_src = Path(model.export(format="onnx", imgsz=imgsz, nms=False))
    coreml_src = Path(model.export(format="coreml", imgsz=imgsz, half=True, nms=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dst = out_dir / ONNX_NAME
    coreml_dst = out_dir / COREML_NAME
    shutil.move(str(onnx_src), str(onnx_dst))
    shutil.move(str(coreml_src), str(coreml_dst))
    return onnx_dst, coreml_dst


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export yolov8n-pose to ONNX and Core ML."
    )
    parser.add_argument("--weights", default="yolov8n-pose.pt")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--imgsz", type=int, default=640)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    for target in (out_dir / ONNX_NAME, out_dir / COREML_NAME):
        if target.exists():
            print(
                f"{target} already exists; remove it or pick another --out-dir",
                file=sys.stderr,
            )
            return 2
    try:
        _import_yolo()
    except ImportError:
        print(INSTALL_HINT, file=sys.stderr)
        return 2
    onnx_path, coreml_path = export_models(Path(args.weights), out_dir, args.imgsz)
    print(f"wrote {onnx_path} and {coreml_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
