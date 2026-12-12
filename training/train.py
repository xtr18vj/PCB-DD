"""Phase 3: Train YOLO11 Nano on PCB-MDD-Curated and export models/best.pt."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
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

DEFAULT_DATA_YAML = PROJECT_ROOT / "config" / "data.yaml"
DEFAULT_OUTPUT_MODEL = PROJECT_ROOT / "models" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11n for PCB defect detection.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base YOLO11 weights")
    parser.add_argument("--epochs", type=int, default=100, help="Total training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (16 fits 6GB VRAM cleanly)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=2, help="Dataloader workers (low for Windows RAM)")
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs" / "detect", help="Runs directory")
    parser.add_argument("--name", type=str, default="pcb_yolo11n", help="Experiment name")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = args.data.resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    cuda_available = torch.cuda.is_available()
    device = 0 if cuda_available else "cpu"
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        logger.info("Using CUDA device 0: %s", gpu_name)
    else:
        logger.warning("CUDA not available; falling back to CPU training.")

    model = YOLO(args.model)
    logger.info(
        "Starting training: epochs=%d, batch=%d, imgsz=%d, patience=%d, workers=%d",
        args.epochs,
        args.batch,
        args.imgsz,
        args.patience,
        args.workers,
    )

    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch if cuda_available else min(args.batch, 8),
        patience=args.patience,
        workers=args.workers,
        device=device,
        amp=cuda_available,
        cache=False,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected best weights not found at {best_weights}")

    DEFAULT_OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, DEFAULT_OUTPUT_MODEL)
    logger.info("Saved best model weights to %s", DEFAULT_OUTPUT_MODEL)


if __name__ == "__main__":
    main()
