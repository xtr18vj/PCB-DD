import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent.parent / ".ultralytics"))

import torch
from ultralytics import YOLO
import numpy as np
import cv2

# Load the best checkpoint once at import time
MODEL_PATH = Path(__file__).parent.parent / "models" / "pcb_yolo11n_best.pt"
model = YOLO(str(MODEL_PATH))

def run_inference(image_path: Path, conf_thr: float = 0.5):
    """
    Returns a list of dicts:
        {"class": str, "confidence": float, "bbox": [x1, y1, x2, y2]}
    Also saves an annotated copy next to the original.
    """
    # Ensure image path is a string for YOLO
    results = model.predict(str(image_path), conf=conf_thr, save=False)
    pred = results[0]

    detections = []
    for cls, conf, box in zip(pred.boxes.cls, pred.boxes.conf, pred.boxes.xyxy):
        detections.append({
            "class": model.names[int(cls)],
            "confidence": float(conf),
            "bbox": [float(v) for v in box]
        })

    # ---- create annotated image ----
    img = cv2.imread(str(image_path))
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        label = f"{det['class']} {det['confidence']:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    annotated_path = image_path.parent / f"{image_path.stem}_annotated{image_path.suffix}"
    cv2.imwrite(str(annotated_path), img)

    overall_conf = np.mean([d["confidence"] for d in detections]) if detections else 0.0
    return detections, annotated_path, overall_conf
