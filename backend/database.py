import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "inspections.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            image_path TEXT NOT NULL,
            annotated_path TEXT NOT NULL,
            defect_counts TEXT,
            overall_confidence REAL,
            pass_fail TEXT,
            detections_json TEXT
        )
        """
    )
    cur.execute("PRAGMA table_info(inspections)")
    cols = {row[1] for row in cur.fetchall()}
    if "detections_json" not in cols:
        cur.execute("ALTER TABLE inspections ADD COLUMN detections_json TEXT")
    ins_id = cur.lastrowid
    conn.commit()
    conn.close()
    return ins_id

def insert_record(timestamp, image_path, annotated_path,
                 defect_counts, overall_confidence, pass_fail,
                 detections_json="[]"):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO inspections
        (timestamp, image_path, annotated_path, defect_counts,
         overall_confidence, pass_fail, detections_json)
        VALUES (?,?,?,?,?,?,?)
        """,
        (timestamp, str(image_path), str(annotated_path),
         defect_counts, overall_confidence, pass_fail, detections_json)
    )
    ins_id = cur.lastrowid
    conn.commit()
    conn.close()
    return ins_id

def fetch_latest(limit: int = 10):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM inspections ORDER BY id DESC LIMIT ?",
        (limit,)
    )
    rows = cur.fetchall()
    conn.close()
    return rows
