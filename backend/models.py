from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class AlertIn(BaseModel):
    vehicle_id: int = Field(..., ge=0)
    risk_count: int = Field(..., ge=1)
    severity: str = Field(default="medium")
    event_time: datetime
    source_video: str | None = None
    last_known_x: float | None = None
    last_known_y: float | None = None
    action_type: str | None = None
    image_path: str | None = None


class AlertOut(AlertIn):
    id: int


class StatsOut(BaseModel):
    total_alerts: int
    high_risk_vehicles: int
    avg_risk_count: float


class AnalyticsOut(BaseModel):
    safe_vehicles: int
    high_risk_vehicles: int
    critical_alerts: int
    action_breakdown: dict[str, int]
    critical_timeline: list[dict[str, int | str]]


class TimelinePoint(BaseModel):
    frame_idx: int
    time_sec: float
    state: str


class VideoAnalyticsResponse(BaseModel):
    timeline: list[TimelinePoint]
    cycle_metrics: dict
    state_distribution: dict[str, int]
    fps: float
    duration_sec: float
    total_frames: int
    station: str | None = None
    skip_frames: int
    violations: list[AlertOut] = []
