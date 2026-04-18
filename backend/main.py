from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
import shutil
import time
from threading import Thread
from uuid import uuid4
from collections import Counter
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

from ai_engine.near_miss import process_video
from backend.database import get_connection, init_db, rows_to_dicts
from backend.models import AlertIn, AlertOut, AnalyticsOut, StatsOut, VideoAnalyticsResponse
from backend.src.analytics.temporal import compute_cycles


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Near-Miss AI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = Path.home() / ".near_miss_runtime"
UPLOADS_DIR = RUNTIME_ROOT / "uploads"
OUTPUTS_DIR = RUNTIME_ROOT / "outputs"
EVENT_IMAGES_DIR = OUTPUTS_DIR / "event_images"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
EVENT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(OUTPUTS_DIR)), name="media")
PROCESS_JOBS: dict[str, dict] = {}
DEFAULT_MODEL_PATH = "yolo11n.pt" if (PROJECT_ROOT / "yolo11n.pt").exists() else "yolo11l.pt"
YOLO_MODEL_CACHE: dict[str, YOLO] = {}


def _state_from_name(name: str) -> str:
    low = name.lower()
    if "red" in low:
        return "red"
    if "yellow" in low or "amber" in low:
        return "yellow"
    if "green" in low:
        return "green"
    return "unknown"


def _load_model(model_path: str) -> YOLO:
    if model_path not in YOLO_MODEL_CACHE:
        YOLO_MODEL_CACHE[model_path] = YOLO(model_path)
    return YOLO_MODEL_CACHE[model_path]


def _run_processing_job(job_id: str, saved_video: Path):
    try:
        PROCESS_JOBS[job_id]["status"] = "processing"
        PROCESS_JOBS[job_id]["started_at"] = datetime.utcnow().isoformat()
        start_ts = time.time()
        processed_video = OUTPUTS_DIR / f"processed_{saved_video.stem}.mp4"
        csv_output = OUTPUTS_DIR / f"alerts_{saved_video.stem}.csv"

        def on_progress(current: int, total: int):
            PROCESS_JOBS[job_id]["processed_frames"] = current
            PROCESS_JOBS[job_id]["total_frames"] = total
            if total > 0:
                PROCESS_JOBS[job_id]["progress_pct"] = round((current / total) * 100, 1)

        alerts = process_video(
            video_path=saved_video,
            model_path=DEFAULT_MODEL_PATH,
            output_video=processed_video,
            csv_output=csv_output,
            event_images_dir=EVENT_IMAGES_DIR,
            frame_stride=3,
            resize_width=960,
            tracker="bytetrack.yaml",
            progress_callback=on_progress,
        )

        normalized_alerts = []
        for alert in alerts:
            image_path = alert.get("image_path")
            relative_image = None
            if image_path:
                try:
                    relative_image = Path(image_path).resolve().relative_to(OUTPUTS_DIR.resolve()).as_posix()
                except ValueError:
                    relative_image = None
            normalized_alerts.append(
                {
                    **alert,
                    "image_path": relative_image,
                }
            )

        conn = get_connection()
        cursor = conn.cursor()
        payload = [
            (
                a["vehicle_id"],
                a["risk_count"],
                a["severity"],
                a["event_time"],
                a.get("source_video"),
                a.get("last_known_x"),
                a.get("last_known_y"),
                a.get("action_type"),
                a.get("image_path"),
            )
            for a in normalized_alerts
        ]
        if payload:
            cursor.executemany(
                """
                INSERT INTO alerts (
                    vehicle_id, risk_count, severity, event_time, source_video, last_known_x, last_known_y, action_type, image_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
        conn.commit()
        conn.close()
        PROCESS_JOBS[job_id] = {
            **PROCESS_JOBS[job_id],
            "status": "completed",
            "processed_alerts": len(normalized_alerts),
            "processed_video": str(processed_video),
            "csv_output": str(csv_output),
            "completed_at": datetime.utcnow().isoformat(),
            "elapsed_s": round(time.time() - start_ts, 2),
        }
    except Exception as exc:
        PROCESS_JOBS[job_id] = {
            **PROCESS_JOBS.get(job_id, {}),
            "status": "failed",
            "error": str(exc),
            "completed_at": datetime.utcnow().isoformat(),
        }


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "near-miss-api"}


@app.post("/api/detect/video", response_model=VideoAnalyticsResponse)
async def detect_video(
    file: UploadFile = File(...),
    station: str | None = None,
    skip_frames: int = 5,
):
    if skip_frames < 1:
        raise HTTPException(status_code=400, detail="skip_frames must be >= 1")
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_video_path = Path(tmp.name)

    cap = None
    try:
        cap = cv2.VideoCapture(str(temp_video_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open uploaded video")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = float(total_frames / fps) if fps > 0 else 0.0

        model_path = str(PROJECT_ROOT / DEFAULT_MODEL_PATH) if (PROJECT_ROOT / DEFAULT_MODEL_PATH).exists() else DEFAULT_MODEL_PATH
        try:
            model = _load_model(model_path)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Failed to load YOLO model weights. Verify the .pt file is valid "
                    "or delete corrupted weights to allow a fresh download."
                ),
            ) from exc

        timeline: list[dict] = []
        state_counter: Counter[str] = Counter()
        class_names = model.names if hasattr(model, "names") else {}

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % skip_frames != 0:
                frame_idx += 1
                continue

            pred = model.predict(frame, conf=0.25, verbose=False)
            top_state = "unknown"
            top_conf = -1.0
            if pred and len(pred) > 0 and pred[0].boxes is not None:
                boxes = pred[0].boxes
                confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.array([])
                classes = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.array([], dtype=int)
                for cls_id, conf in zip(classes, confs):
                    cls_name = str(class_names.get(cls_id, cls_id))
                    mapped = _state_from_name(cls_name)
                    if conf > top_conf:
                        top_conf = float(conf)
                        top_state = mapped

            point = {
                "frame_idx": frame_idx,
                "time_sec": round(frame_idx / fps, 3),
                "state": top_state,
            }
            timeline.append(point)
            state_counter[top_state] += 1
            frame_idx += 1

        cap.release()
        timeline_df = pd.DataFrame(timeline)
        timeline_result = timeline_df.to_dict(orient="records") if not timeline_df.empty else []
        cycle_metrics = compute_cycles(timeline_result)
        state_distribution = {
            state: int(state_counter.get(state, 0))
            for state in ["red", "yellow", "green", "unknown"]
        }

        processed_video = OUTPUTS_DIR / f"detect_{temp_video_path.stem}.mp4"
        csv_output = OUTPUTS_DIR / f"detect_{temp_video_path.stem}.csv"
        raw_violations = process_video(
            video_path=temp_video_path,
            model_path=DEFAULT_MODEL_PATH,
            output_video=processed_video,
            csv_output=csv_output,
            event_images_dir=EVENT_IMAGES_DIR,
            frame_stride=max(skip_frames, 2),
            resize_width=960,
            tracker="bytetrack.yaml",
        )

        normalized_violations: list[dict] = []
        for item in raw_violations:
            image_path = item.get("image_path")
            relative_image = None
            if image_path:
                try:
                    relative_image = Path(image_path).resolve().relative_to(OUTPUTS_DIR.resolve()).as_posix()
                except ValueError:
                    relative_image = None
            normalized_violations.append({**item, "image_path": relative_image})

        created_violations: list[dict] = []
        if normalized_violations:
            conn = get_connection()
            cursor = conn.cursor()
            for item in normalized_violations:
                cursor.execute(
                    """
                    INSERT INTO alerts (
                        vehicle_id, risk_count, severity, event_time, source_video, last_known_x, last_known_y, action_type, image_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["vehicle_id"],
                        item["risk_count"],
                        item["severity"],
                        item["event_time"],
                        item.get("source_video"),
                        item.get("last_known_x"),
                        item.get("last_known_y"),
                        item.get("action_type"),
                        item.get("image_path"),
                    ),
                )
                new_id = cursor.lastrowid
                created_violations.append({**item, "id": new_id})
            conn.commit()
            conn.close()

        return VideoAnalyticsResponse(
            timeline=timeline_result,
            cycle_metrics=cycle_metrics,
            state_distribution=state_distribution,
            fps=round(fps, 3),
            duration_sec=round(duration_sec, 3),
            total_frames=total_frames,
            station=station,
            skip_frames=skip_frames,
            violations=created_violations,
        )
    finally:
        if cap is not None:
            cap.release()
        if temp_video_path.exists():
            try:
                temp_video_path.unlink(missing_ok=True)
            except PermissionError:
                # Windows may keep temporary file handles briefly; ignore cleanup race.
                pass


@app.get("/alerts", response_model=list[AlertOut])
def get_alerts():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM alerts ORDER BY event_time DESC, id DESC")
    data = rows_to_dicts(cursor.fetchall())
    conn.close()
    return data


@app.get("/alerts/{alert_id}", response_model=AlertOut)
def get_alert(alert_id: int):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Alert not found")
    return dict(row)


@app.post("/alerts", response_model=AlertOut, status_code=201)
def create_alert(alert: AlertIn):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO alerts (
            vehicle_id, risk_count, severity, event_time, source_video, last_known_x, last_known_y, action_type, image_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            alert.vehicle_id,
            alert.risk_count,
            alert.severity,
            alert.event_time.isoformat(),
            alert.source_video,
            alert.last_known_x,
            alert.last_known_y,
            alert.action_type,
            alert.image_path,
        ),
    )
    conn.commit()
    new_id = cursor.lastrowid
    cursor.execute("SELECT * FROM alerts WHERE id = ?", (new_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row)


@app.post("/alerts/bulk", response_model=dict)
def create_alerts_bulk(alerts: list[AlertIn]):
    if not alerts:
        return {"created": 0}
    conn = get_connection()
    cursor = conn.cursor()
    payload = [
        (
            a.vehicle_id,
            a.risk_count,
            a.severity,
            a.event_time.isoformat(),
            a.source_video,
            a.last_known_x,
            a.last_known_y,
            a.action_type,
            a.image_path,
        )
        for a in alerts
    ]
    cursor.executemany(
        """
        INSERT INTO alerts (
            vehicle_id, risk_count, severity, event_time, source_video, last_known_x, last_known_y, action_type, image_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        payload,
    )
    conn.commit()
    created = cursor.rowcount
    conn.close()
    return {"created": created}


@app.get("/stats", response_model=StatsOut)
def get_stats():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) AS count FROM alerts")
    total_alerts = cursor.fetchone()["count"]

    cursor.execute("SELECT COUNT(DISTINCT vehicle_id) AS count FROM alerts WHERE risk_count >= 3")
    high_risk_vehicles = cursor.fetchone()["count"]

    cursor.execute("SELECT AVG(risk_count) AS avg_risk FROM alerts")
    avg_row = cursor.fetchone()
    avg_risk = avg_row["avg_risk"] if avg_row and avg_row["avg_risk"] is not None else 0.0
    conn.close()

    return StatsOut(
        total_alerts=total_alerts,
        high_risk_vehicles=high_risk_vehicles,
        avg_risk_count=round(float(avg_risk), 2),
    )


@app.get("/analytics", response_model=AnalyticsOut)
def get_analytics():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(DISTINCT vehicle_id) AS total FROM alerts")
    total_vehicles = cursor.fetchone()["total"]
    cursor.execute("SELECT COUNT(DISTINCT vehicle_id) AS risky FROM alerts WHERE risk_count >= 3")
    risky_vehicles = cursor.fetchone()["risky"]
    safe_vehicles = max(total_vehicles - risky_vehicles, 0)

    cursor.execute("SELECT COUNT(*) AS total FROM alerts WHERE severity = 'critical'")
    critical_alerts = cursor.fetchone()["total"]

    cursor.execute(
        """
        SELECT COALESCE(action_type, 'Unclassified') AS action, COUNT(*) AS count
        FROM alerts
        GROUP BY action
        ORDER BY count DESC
        """
    )
    action_breakdown = {row["action"]: row["count"] for row in cursor.fetchall()}

    cursor.execute(
        """
        SELECT strftime('%Y-%m-%d %H:00', event_time) AS hour_bucket, COUNT(*) AS count
        FROM alerts
        WHERE severity = 'critical'
        GROUP BY hour_bucket
        ORDER BY hour_bucket
        """
    )
    critical_timeline = [{"time": row["hour_bucket"], "count": row["count"]} for row in cursor.fetchall()]
    conn.close()

    return AnalyticsOut(
        safe_vehicles=safe_vehicles,
        high_risk_vehicles=risky_vehicles,
        critical_alerts=critical_alerts,
        action_breakdown=action_breakdown,
        critical_timeline=critical_timeline,
    )


@app.post("/process-video")
async def process_video_upload(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    now_token = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    saved_video = UPLOADS_DIR / f"{now_token}_{Path(file.filename).name}"
    with saved_video.open("wb") as out_file:
        shutil.copyfileobj(file.file, out_file)
    job_id = str(uuid4())
    PROCESS_JOBS[job_id] = {
        "status": "queued",
        "uploaded_video": str(saved_video),
        "created_at": datetime.utcnow().isoformat(),
    }
    Thread(target=_run_processing_job, args=(job_id, saved_video), daemon=True).start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/process-video/{job_id}")
def get_processing_status(job_id: str):
    job = PROCESS_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/alerts/{alert_id}/send-warning")
def send_warning_alert(alert_id: int):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM alerts WHERE id = ?", (alert_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Alert not found")
    return {"alert_id": alert_id, "status": "alert sent"}


@app.post("/seed")
def seed_demo_data():
    now = datetime.utcnow().isoformat()
    conn = get_connection()
    cursor = conn.cursor()
    demo = [
        (101, 2, "medium", now, "test_videos/4.mp4", 512.0, 233.0),
        (205, 4, "high", now, "test_videos/4.mp4", 634.0, 190.0),
        (319, 3, "critical", now, "test_videos/4.mp4", 701.0, 276.0),
    ]
    cursor.executemany(
        """
        INSERT INTO alerts (
            vehicle_id, risk_count, severity, event_time, source_video, last_known_x, last_known_y, action_type, image_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (*demo[0], "Close Proximity Alert", None),
            (*demo[1], "Aggressive Close Merge", None),
            (*demo[2], "Critical Tailgating Risk", None),
        ],
    )
    conn.commit()
    inserted = cursor.rowcount
    conn.close()
    return {"seeded": inserted}
