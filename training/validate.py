"""Phase 3: Evaluate trained YOLO11n model on the test split."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

import torch
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "best.pt"
DEFAULT_DATA_YAML = PROJECT_ROOT / "config" / "data.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PCB defect detection model on test set.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to trained .pt weights")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="Path to data.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Dataset split")
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image size")
    parser.add_argument("--batch", type=int, default=16, help="Evaluation batch size")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = args.weights.resolve()
    data_yaml = args.data.resolve()

    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    device = 0 if torch.cuda.is_available() else "cpu"
    logger.info("Evaluating %s on split='%s' (device=%s)", weights, args.split, device)

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=2,
        project=str((PROJECT_ROOT / "runs" / "val").resolve()),
        name=f"pcb_eval_{args.split}",
        exist_ok=True,
    )

    print("\n=== Overall Test Metrics ===")
    print(f"Precision (B) : {metrics.box.mp:.4f}")
    print(f"Recall (B)    : {metrics.box.mr:.4f}")
    print(f"mAP50 (B)     : {metrics.box.map50:.4f}")
    print(f"mAP50-95 (B)  : {metrics.box.map:.4f}")

    print("\n=== Per-Class Metrics ===")
    for idx, cls_id in enumerate(metrics.box.ap_class_index):
        name = model.names.get(int(cls_id), str(cls_id))
        p, r, ap50, ap = metrics.box.class_result(idx)
        print(f"Class {cls_id} ({name:<18}): P={p:.4f} | R={r:.4f} | mAP50={ap50:.4f} | mAP50-95={ap:.4f}")


if __name__ == "__main__":
    main()
