from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parents[1] / "alerts.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id INTEGER NOT NULL,
            risk_count INTEGER NOT NULL DEFAULT 0,
            severity TEXT NOT NULL DEFAULT 'low',
            event_time TEXT NOT NULL,
            source_video TEXT,
            last_known_x REAL,
            last_known_y REAL,
            action_type TEXT,
            image_path TEXT
        );
        """
    )
    # Lightweight migrations for existing DB files.
    cursor.execute("PRAGMA table_info(alerts)")
    existing_columns = {row["name"] for row in cursor.fetchall()}
    if "action_type" not in existing_columns:
        cursor.execute("ALTER TABLE alerts ADD COLUMN action_type TEXT")
    if "image_path" not in existing_columns:
        cursor.execute("ALTER TABLE alerts ADD COLUMN image_path TEXT")
    conn.commit()
    conn.close()


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]
