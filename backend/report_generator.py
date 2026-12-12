from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pathlib import Path
from datetime import datetime
from collections import Counter
import io
import json

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from .database import fetch_latest

router = APIRouter()


def _draw_fitted_image(c: canvas.Canvas, img_path: Path, box_x: float, box_y: float, box_w: float, box_h: float, caption: str):
    """Draw an image centered and aspect-fitted inside a bordered box, with caption below."""
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.setFillColor(colors.HexColor("#F8FAFC"))
    c.rect(box_x, box_y, box_w, box_h, stroke=1, fill=1)

    dims = None
    if img_path.exists():
        reader = ImageReader(str(img_path))
        iw, ih = reader.getSize()
        dims = (iw, ih)
        pad = 6
        scale = min((box_w - 2 * pad) / iw, (box_h - 2 * pad) / ih)
        dw, dh = iw * scale, ih * scale
        dx = box_x + (box_w - dw) / 2.0
        dy = box_y + (box_h - dh) / 2.0
        c.drawImage(reader, dx, dy, width=dw, height=dh, preserveAspectRatio=True, mask="auto")
    else:
        c.setFillColor(colors.HexColor("#64748B"))
        c.setFont("Helvetica-Oblique", 10)
        c.drawCentredString(box_x + box_w / 2.0, box_y + box_h / 2.0, "Image file not found")

    c.setFillColor(colors.HexColor("#334155"))
    c.setFont("Helvetica-Bold", 10)
    c.drawCentredString(box_x + box_w / 2.0, box_y - 15, caption)
    return dims


def _draw_footer(c: canvas.Canvas, page_w: float, page_num: int):
    c.setStrokeColor(colors.HexColor("#E2E8F0"))
    c.line(40, 42, page_w - 40, 42)
    c.setFillColor(colors.HexColor("#64748B"))
    c.setFont("Helvetica", 8)
    gen_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.drawString(40, 28, f"Model: pcb_yolo11n_best.pt (YOLO11n)  |  Conf >= 0.50  |  Pass Rule: Overall Conf >= 0.60  |  Generated: {gen_time}")
    c.drawRightString(page_w - 40, 28, f"Page {page_num}")


def _draw_table_header(c: canvas.Canvas, y: float, page_w: float) -> float:
    c.setFillColor(colors.HexColor("#1E293B"))
    c.rect(40, y - 18, page_w - 80, 20, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(48, y - 12, "#")
    c.drawString(75, y - 12, "Defect Class")
    c.drawString(210, y - 12, "Confidence")
    c.drawString(305, y - 12, "Bounding Box [x1, y1, x2, y2]")
    c.drawString(475, y - 12, "Size (px)")
    return y - 20


@router.get("/generate")
def generate_report(ins_id: int):
    rows = fetch_latest(limit=1000)
    record = next((r for r in rows if r[0] == ins_id), None)
    if not record:
        raise HTTPException(status_code=404, detail="Inspection not found")

    _, ts, img_path_str, annotated_path_str, defect_counts, overall_conf, result = record[:7]
    detections_json = record[7] if len(record) > 7 and record[7] else None
    detections = json.loads(detections_json) if detections_json else []

    img_path = Path(img_path_str)
    annotated_path = Path(annotated_path_str)

    if detections:
        counts = Counter(d["class"] for d in detections)
        summary_text = ", ".join(f"{k}: {v}" for k, v in counts.items())
    else:
        summary_text = defect_counts or "None"

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    w, h = A4
    page_num = 1

    # ---- Header Banner ----
    c.setFillColor(colors.HexColor("#0F172A"))
    c.rect(0, h - 78, w, 78, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, h - 38, "PCB Defect Inspection Report")
    c.setFont("Helvetica", 10)
    c.setFillColor(colors.HexColor("#CBD5E1"))
    c.drawString(40, h - 56, "Automated Visual Inspection System  •  YOLO11n")

    # Status Badge
    badge_color = colors.HexColor("#16A34A") if result == "PASS" else colors.HexColor("#DC2626")
    c.setFillColor(badge_color)
    c.roundRect(w - 130, h - 58, 90, 32, 6, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 14)
    c.drawCentredString(w - 85, h - 47, str(result))

    # ---- Side-by-Side Images (drawn first to get resolution for metadata) ----
    img_section_top = h - 220
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, img_section_top, "Visual Inspection Comparison")

    box_w = 248
    box_h = 195
    box_y = img_section_top - 10 - box_h
    orig_dims = _draw_fitted_image(c, img_path, 40, box_y, box_w, box_h, "Original PCB Image")
    _draw_fitted_image(c, annotated_path, 307, box_y, box_w, box_h, "Annotated Detection Image")

    # ---- Summary Metadata Card ----
    card_y = h - 198
    card_h = 104
    c.setFillColor(colors.HexColor("#F8FAFC"))
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.roundRect(40, card_y, w - 80, card_h, 6, stroke=1, fill=1)

    res_str = f"{orig_dims[0]} x {orig_dims[1]} px" if orig_dims else "N/A"
    formatted_ts = ts.replace("T", " ")[:19] if ts else "N/A"

    c.setFillColor(colors.HexColor("#334155"))
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(54, card_y + 82, "Inspection ID:")
    c.drawString(54, card_y + 62, "Timestamp:")
    c.drawString(54, card_y + 42, "Image File:")
    c.drawString(54, card_y + 22, "Resolution:")

    c.setFont("Helvetica", 9.5)
    c.drawString(140, card_y + 82, f"#{ins_id}")
    c.drawString(140, card_y + 62, formatted_ts)
    c.drawString(140, card_y + 42, img_path.name[:32])
    c.drawString(140, card_y + 22, res_str)

    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(310, card_y + 82, "Status:")
    c.drawString(310, card_y + 62, "Overall Confidence:")
    c.drawString(310, card_y + 42, "Total Defects:")
    c.drawString(310, card_y + 22, "Defect Summary:")

    c.setFont("Helvetica", 9.5)
    c.setFillColor(badge_color)
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(420, card_y + 82, str(result))
    c.setFillColor(colors.HexColor("#334155"))
    c.setFont("Helvetica", 9.5)
    c.drawString(420, card_y + 62, f"{overall_conf:.3f} ({overall_conf * 100:.1f}%)")
    c.drawString(420, card_y + 42, str(len(detections)) if detections_json is not None else "See summary")
    c.drawString(420, card_y + 22, summary_text[:34] + ("..." if len(summary_text) > 34 else ""))

    # ---- Detailed Detections Table ----
    table_title_y = box_y - 42
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, table_title_y, "Detected Defects Breakdown")

    y = _draw_table_header(c, table_title_y - 10, w)

    if detections:
        for idx, det in enumerate(detections, start=1):
            if y < 68:
                _draw_footer(c, w, page_num)
                c.showPage()
                page_num += 1
                c.setFillColor(colors.HexColor("#0F172A"))
                c.setFont("Helvetica-Bold", 12)
                c.drawString(40, h - 45, f"Detected Defects Breakdown (continued - Inspection #{ins_id})")
                y = _draw_table_header(c, h - 60, w)

            if idx % 2 == 0:
                c.setFillColor(colors.HexColor("#F8FAFC"))
                c.rect(40, y - 16, w - 80, 18, stroke=0, fill=1)

            x1, y1, x2, y2 = det["bbox"]
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            conf = det["confidence"]

            c.setFillColor(colors.HexColor("#1E293B"))
            c.setFont("Helvetica", 9)
            c.drawString(48, y - 11, str(idx))
            c.drawString(75, y - 11, str(det["class"]))
            c.drawString(210, y - 11, f"{conf:.3f} ({conf * 100:.1f}%)")
            c.drawString(305, y - 11, f"[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
            c.drawString(475, y - 11, f"{bw:.0f} x {bh:.0f}")
            y -= 18
    else:
        c.setFillColor(colors.HexColor("#64748B"))
        c.setFont("Helvetica-Oblique", 9.5)
        msg = "No defects detected." if detections_json is not None else "Detailed bounding-box list not recorded for this earlier inspection."
        c.drawString(48, y - 16, msg)

    _draw_footer(c, w, page_num)
    c.showPage()
    c.save()
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="pcb_inspection_{ins_id}.pdf"'},
    )
