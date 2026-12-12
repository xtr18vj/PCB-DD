"""Phase 3: Quick CLI prediction utility for testing trained PCB defect weights."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

import torch
from ultralytics import YOLO

DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PCB defect prediction on image(s).")
    parser.add_argument("--source", type=str, required=True, help="Image file or directory path")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to trained .pt weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = args.weights.resolve()
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=device,
        save=True,
        project=str((PROJECT_ROOT / "runs" / "predict").resolve()),
        name="pcb_cli_predict",
        exist_ok=True,
    )

    for res in results:
        print(f"\nImage: {res.path}")
        if res.boxes is None or len(res.boxes) == 0:
            print("  No defects detected above threshold.")
            continue
        for box in res.boxes:
            cls_id = int(box.cls.item())
            cls_name = model.names.get(cls_id, str(cls_id))
            conf = float(box.conf.item())
            x1, y1, x2, y2 = [round(v, 2) for v in box.xyxy[0].tolist()]
            print(f"  [{cls_id}] {cls_name} | conf={conf:.4f} | bbox=({x1}, {y1}, {x2}, {y2})")


if __name__ == "__main__":
    main()
