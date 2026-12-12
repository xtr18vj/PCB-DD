import uvicorn
import json
from collections import Counter
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from pathlib import Path
import shutil
from datetime import datetime

from .detection import run_inference
from .database import init_db, insert_record, fetch_latest

app = FastAPI(title="PCB‑Defect Inspection API")
init_db()

@app.post("/inspect")
async def inspect(
    file: UploadFile = File(...),
    conf_thr: float = Query(0.5, ge=0.05, le=0.99),
):
    # Save uploaded file
    upload_dir = Path(__file__).parent / "uploads"
    upload_dir.mkdir(exist_ok=True)
    tmp_path = upload_dir / file.filename
    with tmp_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    # Run inference
    try:
        detections, annotated_path, overall_conf = run_inference(tmp_path, conf_thr=conf_thr)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    # Simple PASS/FAIL rule
    result = "PASS" if overall_conf >= 0.6 else "FAIL"
    # Store in DB
    timestamp = datetime.now().isoformat()
    counts = Counter(d["class"] for d in detections)
    defect_counts = ", ".join(f"{cls}: {cnt}" for cls, cnt in counts.items()) if counts else "None"
    ins_id = insert_record(
        timestamp,
        tmp_path,
        annotated_path,
        defect_counts,
        overall_conf,
        result,
        detections_json=json.dumps(detections),
    )
    return {
        "id": ins_id,
        "timestamp": timestamp,
        "detections": detections,
        "annotated_image": str(annotated_path),
        "overall_confidence": overall_conf,
        "result": result,
    }

@app.get("/latest")
def latest(limit: int = 10):
    rows = fetch_latest(limit)
    keys = ["id", "timestamp", "image_path", "annotated_path", "defect_counts", "overall_confidence", "pass_fail"]
    return [dict(zip(keys, r)) for r in rows]

# Mount report generator (defined in backend/report_generator.py)
from .report_generator import router as report_router
app.include_router(report_router, prefix="/report")

if __name__ == "__main__":
    uvicorn.run("backend.server:app", host="0.0.0.0", port=8000, reload=False)
