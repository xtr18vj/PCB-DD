import base64
import io
from collections import Counter, defaultdict
from pathlib import Path

import requests
import streamlit as st
from PIL import Image

API_URL = "http://localhost:8000"  # adjust if server runs elsewhere

st.set_page_config(
    page_title="PCB Defect Inspection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Subtle custom styling ----
st.markdown(
    """
    <style>
    .status-badge {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.04em;
    }
    .status-pass {
        background-color: #16a34a22;
        color: #16a34a;
        border: 1px solid #16a34a66;
    }
    .status-fail {
        background-color: #dc262622;
        color: #dc2626;
        border: 1px solid #dc262666;
    }
    .class-pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        margin: 0.2rem 0.35rem 0.2rem 0;
        border-radius: 6px;
        background-color: rgba(100, 116, 139, 0.14);
        border: 1px solid rgba(100, 116, 139, 0.3);
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_table(rows):
    """Render a list of dicts as a Markdown table (avoids pyarrow/NumPy conflicts)."""
    if not rows:
        return
    headers = list(rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        vals = []
        for h in headers:
            v = row.get(h, "")
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            elif isinstance(v, list):
                vals.append("[" + ", ".join(f"{x:.1f}" if isinstance(x, float) else str(x) for x in v) + "]")
            else:
                vals.append(str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(vals) + " |")
    st.markdown("\n".join(lines))


def check_backend_health():
    try:
        r = requests.get(f"{API_URL}/latest?limit=1", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def format_detection_rows(detections):
    formatted = []
    for idx, d in enumerate(detections, start=1):
        x1, y1, x2, y2 = d["bbox"]
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        formatted.append(
            {
                "#": idx,
                "Defect Class": d["class"],
                "Confidence": f"{d['confidence']:.3f} ({d['confidence'] * 100:.1f}%)",
                "Bounding Box [x1, y1, x2, y2]": f"[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]",
                "Size (px)": f"{bw:.0f} x {bh:.0f}",
            }
        )
    return formatted


# ---- Sidebar ----
with st.sidebar:
    st.header("Inspection Settings")
    conf_thr = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Minimum YOLO detection confidence required to report a defect.",
    )
    st.caption("Pass Rule: Overall Confidence >= 0.60")

    st.divider()
    st.subheader("System Status")
    backend_ok = check_backend_health()
    if backend_ok:
        st.success("FastAPI Backend: Connected")
    else:
        st.error("FastAPI Backend: Unreachable")

    st.divider()
    st.subheader("Model & Defect Classes")
    st.markdown("**Model:** `pcb_yolo11n_best.pt` (YOLO11n)")
    st.markdown(
        "\n".join(
            [
                "- Missing Hole",
                "- Depaneling Damage",
                "- Open Circuit",
                "- Short",
                "- Spur",
                "- Spurious Copper",
            ]
        )
    )


# ---- Header ----
st.title("PCB Defect Inspection Dashboard")
st.caption("Automated Visual Inspection • Real-time YOLO11n Defect Detection & PDF Reporting")

tab_inspect, tab_history = st.tabs(["Live Inspection", "Inspection History & Reports"])

# =====================================================================
# TAB 1: LIVE INSPECTION
# =====================================================================
with tab_inspect:
    uploaded = st.file_uploader(
        "Upload a PCB image to inspect (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded is None:
        st.info("Upload a PCB image above to run automated defect detection, view bounding boxes, and generate a PDF report.")
    else:
        img_bytes = uploaded.getvalue()
        pil_img = Image.open(io.BytesIO(img_bytes))
        img_w, img_h = pil_img.size

        cache_key = (uploaded.name, len(img_bytes), conf_thr)
        if st.session_state.get("last_cache_key") != cache_key:
            files = {"file": (uploaded.name, img_bytes)}
            with st.spinner("Running YOLO11n defect inspection..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/inspect",
                        files=files,
                        params={"conf_thr": conf_thr},
                        timeout=60,
                    )
                    if resp.status_code == 200:
                        st.session_state["last_cache_key"] = cache_key
                        st.session_state["last_result"] = resp.json()
                        st.session_state["last_error"] = None
                    else:
                        st.session_state["last_result"] = None
                        st.session_state["last_error"] = f"Server error ({resp.status_code}): {resp.text}"
                except Exception as exc:
                    st.session_state["last_result"] = None
                    st.session_state["last_error"] = f"Request failed: {exc}"

        if st.session_state.get("last_error"):
            st.error(st.session_state["last_error"])
        elif st.session_state.get("last_result"):
            data = st.session_state["last_result"]
            detections = data.get("detections", [])
            overall_conf = data.get("overall_confidence", 0.0)
            result_label = data.get("result", "FAIL")
            ins_id = data.get("id")
            ts_str = data.get("timestamp", "").replace("T", " ")[:19]

            # ---- Top KPI Row ----
            badge_cls = "status-pass" if result_label == "PASS" else "status-fail"
            st.markdown(
                f'<span class="status-badge {badge_cls}">STATUS: {result_label}</span>'
                + (f"&nbsp;&nbsp; **Inspection ID:** `#{ins_id}`" if ins_id else "")
                + (f"&nbsp;&nbsp; **Timestamp:** `{ts_str}`" if ts_str else ""),
                unsafe_allow_html=True,
            )
            st.write("")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Result", result_label)
            k2.metric("Total Defects", len(detections))
            k3.metric("Overall Confidence", f"{overall_conf * 100:.1f}%")
            k4.metric("Resolution", f"{img_w} x {img_h} px")

            st.divider()

            # ---- Side-by-Side Visual Comparison ----
            st.subheader("Visual Inspection Comparison")
            col_orig, col_ann = st.columns(2)
            with col_orig:
                st.image(img_bytes, caption=f"Original: {uploaded.name} ({img_w}x{img_h})", use_container_width=True)
            with col_ann:
                annotated_path = Path(data["annotated_image"])
                if annotated_path.is_file():
                    b64 = base64.b64encode(annotated_path.read_bytes()).decode()
                    st.image(
                        f"data:image/png;base64,{b64}",
                        caption=f"Annotated Detections ({len(detections)} found at conf >= {conf_thr:.2f})",
                        use_container_width=True,
                    )
                else:
                    st.warning("Annotated image file not found on disk.")

            st.divider()

            # ---- Per-Class Summary & Detections Table ----
            st.subheader("Defect Breakdown")
            if detections:
                counts = Counter(d["class"] for d in detections)
                confs_by_cls = defaultdict(list)
                for d in detections:
                    confs_by_cls[d["class"]].append(d["confidence"])

                pills_html = "".join(
                    f'<span class="class-pill"><strong>{cls}</strong>: {cnt} '
                    f'(avg {sum(confs_by_cls[cls]) / len(confs_by_cls[cls]) * 100:.1f}%)</span>'
                    for cls, cnt in counts.items()
                )
                st.markdown(pills_html, unsafe_allow_html=True)
                st.write("")
                render_table(format_detection_rows(detections))
            else:
                st.info(f"No defects detected above confidence threshold {conf_thr:.2f}.")

            # ---- Direct PDF Download ----
            if ins_id is not None:
                st.divider()
                st.subheader("Export Inspection Report")
                try:
                    pdf_resp = requests.get(f"{API_URL}/report/generate", params={"ins_id": ins_id}, timeout=15)
                    if pdf_resp.status_code == 200:
                        st.download_button(
                            label=f"Download PDF Report (Inspection #{ins_id})",
                            data=pdf_resp.content,
                            file_name=f"pcb_inspection_{ins_id}.pdf",
                            mime="application/pdf",
                            type="primary",
                        )
                    else:
                        st.error("Failed to generate PDF report.")
                except Exception as exc:
                    st.error(f"PDF generation error: {exc}")


# =====================================================================
# TAB 2: INSPECTION HISTORY & REPORTS
# =====================================================================
with tab_history:
    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    with ctrl_col1:
        history_limit = st.selectbox("Records to display", [10, 25, 50, 100], index=0)
    with ctrl_col2:
        st.write("")
        st.write("")
        refresh_clicked = st.button("Refresh History", use_container_width=True)

    try:
        r = requests.get(f"{API_URL}/latest", params={"limit": history_limit}, timeout=5)
        rows = r.json() if r.status_code == 200 else []
    except Exception as exc:
        rows = []
        st.error(f"Could not fetch history: {exc}")

    if rows:
        total_cnt = len(rows)
        pass_cnt = sum(1 for row in rows if row.get("pass_fail") == "PASS")
        avg_conf = sum(row.get("overall_confidence", 0.0) for row in rows) / total_cnt

        h1, h2, h3 = st.columns(3)
        h1.metric("Recent Inspections", total_cnt)
        h2.metric("Pass Rate", f"{(pass_cnt / total_cnt) * 100:.1f}%")
        h3.metric("Avg Confidence", f"{avg_conf * 100:.1f}%")

        st.divider()

        display_rows = [
            {
                "ID": row["id"],
                "Timestamp": row["timestamp"].replace("T", " ")[:19],
                "Image": Path(row["image_path"]).name,
                "Defect Summary": row.get("defect_counts") or "None",
                "Confidence": f"{row.get('overall_confidence', 0.0) * 100:.1f}%",
                "Status": row.get("pass_fail", ""),
            }
            for row in rows
        ]
        render_table(display_rows)

        st.divider()
        st.subheader("Download PDF Report for Any Record")
        id_options = [row["id"] for row in rows]
        selected_id = st.selectbox(
            "Select Inspection ID",
            options=id_options,
            format_func=lambda i: next(
                f"#{r_['id']} — {Path(r_['image_path']).name} ({r_['pass_fail']}, {r_['timestamp'][:19].replace('T', ' ')})"
                for r_ in rows
                if r_["id"] == i
            ),
        )
        if st.button("Prepare PDF Download", type="primary"):
            try:
                pdf_resp = requests.get(f"{API_URL}/report/generate", params={"ins_id": selected_id}, timeout=15)
                if pdf_resp.status_code == 200:
                    st.download_button(
                        label=f"Download PDF (Inspection #{selected_id})",
                        data=pdf_resp.content,
                        file_name=f"pcb_inspection_{selected_id}.pdf",
                        mime="application/pdf",
                    )
                else:
                    st.error("Failed to generate PDF.")
            except Exception as exc:
                st.error(str(exc))
    else:
        st.info("No inspection records found yet. Upload an image in the Live Inspection tab to get started.")
