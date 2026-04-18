from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from ultralytics import YOLO

VEHICLE_CLASSES = [1, 2, 3, 5, 6, 7]
DEFAULT_VIDEO = Path(__file__).resolve().parents[1] / "test_videos" / "4.mp4"


@dataclass
class VehicleState:
    track_id: int
    cx: float
    cy: float
    vx: float
    vy: float
    risk_count: int = 0
    last_seen_frame: int = 0


def speed_magnitude(vx: float, vy: float) -> float:
    return float(np.sqrt(vx**2 + vy**2))


def classify_severity(distance_px: float, relative_speed: float) -> str:
    if distance_px < 50 and relative_speed > 8:
        return "critical"
    if distance_px < 70 and relative_speed > 5:
        return "high"
    if distance_px < 80 and relative_speed > 2:
        return "medium"
    return "low"


def classify_action(distance_px: float, relative_speed: float) -> str:
    if relative_speed > 10:
        return "High Speed Violation"
    if distance_px < 60 and relative_speed > 6:
        return "Unsafe Overtaking"
    if distance_px < 80 and relative_speed > 3:
        return "Mid Risk Proximity Violation"
    return "Safe Driving"


def process_video(
    video_path: Path,
    model_path: str = "yolo11l.pt",
    output_video: Path | None = None,
    csv_output: Path | None = None,
    near_distance_px: float = 80.0,
    event_images_dir: Path | None = None,
    frame_stride: int = 3,
    resize_width: int = 960,
    tracker: str = "bytetrack.yaml",
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    model = get_model(model_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if original_width <= 0 or original_height <= 0:
        original_width, original_height = 1280, 720
    scale = resize_width / float(original_width) if original_width > 0 else 1.0
    width = int(original_width * scale) if scale < 1 else original_width
    height = int(original_height * scale) if scale < 1 else original_height
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    writer = None
    if output_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))

    prev_centers: dict[int, tuple[float, float]] = {}
    states: dict[int, VehicleState] = {}
    frame_idx = 0
    alert_events: list[dict[str, Any]] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_stride > 1 and frame_idx % frame_stride != 0:
            continue
        if width != original_width or height != original_height:
            frame = cv2.resize(frame, (width, height))

        if progress_callback:
            progress_callback(frame_idx, total_frames)

        # Reusing notebook approach: persistent tracking + vehicle class filtering.
        results = model.track(
            frame,
            persist=True,
            classes=VEHICLE_CLASSES,
            verbose=False,
            tracker=tracker,
            imgsz=max(width, 640),
            conf=0.35,
        )
        if not results or results[0].boxes is None or results[0].boxes.id is None:
            if writer:
                writer.write(frame)
            continue

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box.tolist()
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            pv = prev_centers.get(track_id, (cx, cy))
            vx, vy = cx - pv[0], cy - pv[1]
            prev_centers[track_id] = (cx, cy)
            states[track_id] = VehicleState(
                track_id=track_id,
                cx=cx,
                cy=cy,
                vx=vx,
                vy=vy,
                risk_count=states.get(track_id, VehicleState(track_id, cx, cy, 0, 0)).risk_count,
                last_seen_frame=frame_idx,
            )
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (90, 220, 90), 2)
            cv2.putText(
                frame,
                f"ID:{track_id}",
                (int(x1), int(max(y1 - 8, 5))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        visible_ids = [tid for tid, s in states.items() if s.last_seen_frame == frame_idx]
        for a, b in combinations(visible_ids, 2):
            sa, sb = states[a], states[b]
            dist = float(np.hypot(sa.cx - sb.cx, sa.cy - sb.cy))
            rel_speed = speed_magnitude(sa.vx - sb.vx, sa.vy - sb.vy)
            if dist > near_distance_px:
                continue

            severity = classify_severity(dist, rel_speed)
            action_type = classify_action(dist, rel_speed)
            states[a].risk_count += 1
            states[b].risk_count += 1

            midpoint = (int((sa.cx + sb.cx) / 2), int((sa.cy + sb.cy) / 2))
            cv2.line(frame, (int(sa.cx), int(sa.cy)), (int(sb.cx), int(sb.cy)), (0, 0, 255), 2)
            cv2.putText(
                frame,
                f"Near-Miss {severity.upper()}",
                midpoint,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )

            event_time = datetime.now(tz=timezone.utc).isoformat()
            saved_image_paths: dict[int, str | None] = {a: None, b: None}
            if event_images_dir:
                event_images_dir.mkdir(parents=True, exist_ok=True)
                time_token = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
                for track_id, src in ((a, sa), (b, sb)):
                    side = 80
                    x1 = max(int(src.cx) - side, 0)
                    y1 = max(int(src.cy) - side, 0)
                    x2 = min(int(src.cx) + side, frame.shape[1] - 1)
                    y2 = min(int(src.cy) + side, frame.shape[0] - 1)
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    filename = f"vehicle_{track_id}_{time_token}.jpg"
                    image_path = event_images_dir / filename
                    if cv2.imwrite(str(image_path), crop):
                        saved_image_paths[track_id] = str(image_path)

            alert_events.extend(
                [
                    {
                        "vehicle_id": sa.track_id,
                        "risk_count": states[a].risk_count,
                        "severity": severity,
                        "action_type": action_type,
                        "event_time": event_time,
                        "source_video": str(video_path),
                        "last_known_x": round(sa.cx, 2),
                        "last_known_y": round(sa.cy, 2),
                        "image_path": saved_image_paths.get(a),
                    },
                    {
                        "vehicle_id": sb.track_id,
                        "risk_count": states[b].risk_count,
                        "severity": severity,
                        "action_type": action_type,
                        "event_time": event_time,
                        "source_video": str(video_path),
                        "last_known_x": round(sb.cx, 2),
                        "last_known_y": round(sb.cy, 2),
                        "image_path": saved_image_paths.get(b),
                    },
                ]
            )

        # Driver-centered overlay for repeatedly risky vehicles.
        risky_vehicles = [s for s in states.values() if s.risk_count >= 3]
        for s in risky_vehicles:
            cv2.putText(
                frame,
                f"Drive Safe - Vehicle {s.track_id}",
                (int(s.cx), int(s.cy)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2,
            )

        if writer:
            writer.write(frame)

    cap.release()
    if writer:
        writer.release()

    unique_latest: dict[int, dict[str, Any]] = {}
    for event in alert_events:
        unique_latest[event["vehicle_id"]] = event
    final_alerts = list(unique_latest.values())

    if csv_output:
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        with csv_output.open("w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "vehicle_id",
                "risk_count",
                "severity",
                "action_type",
                "event_time",
                "source_video",
                "last_known_x",
                "last_known_y",
                "image_path",
            ]
            writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
            writer_csv.writeheader()
            writer_csv.writerows(final_alerts)

    return final_alerts


@lru_cache(maxsize=2)
def get_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def main():
    parser = argparse.ArgumentParser(description="Near-Miss AI video processor.")
    parser.add_argument("--video", type=str, default=str(DEFAULT_VIDEO))
    parser.add_argument("--model", type=str, default="yolo11l.pt")
    parser.add_argument("--output-video", type=str, default="outputs/processed_near_miss.mp4")
    parser.add_argument("--output-csv", type=str, default="outputs/alerts.csv")
    parser.add_argument("--distance", type=float, default=80.0)
    args = parser.parse_args()

    alerts = process_video(
        video_path=Path(args.video),
        model_path=args.model,
        output_video=Path(args.output_video),
        csv_output=Path(args.output_csv),
        near_distance_px=args.distance,
        event_images_dir=Path("outputs") / "event_images",
    )
    print(f"Processed alerts: {len(alerts)}")


if __name__ == "__main__":
    main()
