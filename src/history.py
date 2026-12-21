"""SQLite persistence for local scan metadata; source images are never stored."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "freshscan_history.sqlite3"


def connect(database_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(database_path: Path = DATABASE_PATH) -> None:
    with closing(connect(database_path)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                scan_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                recognition_label TEXT NOT NULL,
                recognition_confidence REAL NOT NULL
                    CHECK (recognition_confidence >= 0 AND recognition_confidence <= 1),
                recognition_top_predictions TEXT NOT NULL,
                freshness_label TEXT NOT NULL,
                freshness_confidence REAL NOT NULL
                    CHECK (freshness_confidence >= 0 AND freshness_confidence <= 1),
                recognition_model TEXT NOT NULL,
                freshness_model TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_scans_created_at ON scans(created_at DESC)"
        )


def save_scan(
    result: dict[str, Any], database_path: Path = DATABASE_PATH
) -> int:
    initialize_database(database_path)
    recognition = result["recognition"]
    freshness = result["freshness"]
    with closing(connect(database_path)) as connection, connection:
        cursor = connection.execute(
            """
            INSERT INTO scans (
                created_at,
                recognition_label,
                recognition_confidence,
                recognition_top_predictions,
                freshness_label,
                freshness_confidence,
                recognition_model,
                freshness_model
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                recognition["label"],
                float(recognition["confidence"]),
                json.dumps(result["recognition_top_predictions"]),
                freshness["label"],
                float(freshness["confidence"]),
                result["recognition_model"],
                result["freshness_model"],
            ),
        )
        if cursor.lastrowid is None:
            raise sqlite3.DatabaseError("SQLite did not return a scan identifier.")
        return int(cursor.lastrowid)


def list_scans(
    database_path: Path = DATABASE_PATH, limit: int = 100
) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError("limit must be at least one")
    initialize_database(database_path)
    with closing(connect(database_path)) as connection, connection:
        rows = connection.execute(
            """
            SELECT scan_id, created_at, recognition_label,
                   recognition_confidence, recognition_top_predictions,
                   freshness_label, freshness_confidence,
                   recognition_model, freshness_model
            FROM scans
            ORDER BY created_at DESC, scan_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    scans = []
    for row in rows:
        scan = dict(row)
        scan["recognition_top_predictions"] = json.loads(
            scan["recognition_top_predictions"]
        )
        scans.append(scan)
    return scans


def get_scan(
    scan_id: int, database_path: Path = DATABASE_PATH
) -> dict[str, Any] | None:
    initialize_database(database_path)
    with closing(connect(database_path)) as connection, connection:
        row = connection.execute(
            """
            SELECT scan_id, created_at, recognition_label,
                   recognition_confidence, recognition_top_predictions,
                   freshness_label, freshness_confidence,
                   recognition_model, freshness_model
            FROM scans
            WHERE scan_id = ?
            """,
            (scan_id,),
        ).fetchone()
    if row is None:
        return None
    scan = dict(row)
    scan["recognition_top_predictions"] = json.loads(
        scan["recognition_top_predictions"]
    )
    return scan


def delete_scan(scan_id: int, database_path: Path = DATABASE_PATH) -> bool:
    initialize_database(database_path)
    with closing(connect(database_path)) as connection, connection:
        cursor = connection.execute(
            "DELETE FROM scans WHERE scan_id = ?", (scan_id,)
        )
        return cursor.rowcount == 1


def clear_scans(database_path: Path = DATABASE_PATH) -> int:
    initialize_database(database_path)
    with closing(connect(database_path)) as connection, connection:
        cursor = connection.execute("DELETE FROM scans")
        return cursor.rowcount


def scan_count(database_path: Path = DATABASE_PATH) -> int:
    initialize_database(database_path)
    with closing(connect(database_path)) as connection, connection:
        row = connection.execute("SELECT COUNT(*) FROM scans").fetchone()
    return int(row[0])
