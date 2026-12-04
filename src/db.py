"""SQLite persistence layer for FleetIQ incident records."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "fleetiq.db"

LIST_COLUMNS = (
    "vehicle_ids",
    "locations",
    "components",
    "symptoms",
    "measurements",
    "keywords",
)


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with row factory enabled."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the incidents table if it does not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                reported_at TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'manual',
                is_demo INTEGER NOT NULL DEFAULT 0,
                reporter TEXT DEFAULT '',
                raw_text TEXT NOT NULL,
                vehicle_ids TEXT NOT NULL DEFAULT '[]',
                locations TEXT NOT NULL DEFAULT '[]',
                components TEXT NOT NULL DEFAULT '[]',
                symptoms TEXT NOT NULL DEFAULT '[]',
                measurements TEXT NOT NULL DEFAULT '[]',
                keywords TEXT NOT NULL DEFAULT '[]',
                category TEXT NOT NULL,
                severity TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                summary TEXT NOT NULL,
                suggested_action TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_incidents_category ON incidents(category)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_incidents_severity ON incidents(severity)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_incidents_is_demo ON incidents(is_demo)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.commit()


def get_meta(key: str, default: str | None = None, db_path: Path = DB_PATH) -> str | None:
    """Read a metadata flag from SQLite."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT value FROM app_meta WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else default


def set_meta(key: str, value: str, db_path: Path = DB_PATH) -> None:
    """Upsert a metadata flag in SQLite."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_meta (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, str(value)),
        )
        conn.commit()


def _serialize_list(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(list(value or []), ensure_ascii=False)


def _deserialize_row(row: sqlite3.Row) -> dict[str, Any]:
    record = dict(row)
    for col in LIST_COLUMNS:
        raw_val = record.get(col) or "[]"
        try:
            parsed = json.loads(raw_val)
            record[col] = parsed if isinstance(parsed, list) else []
        except (json.JSONDecodeError, TypeError):
            record[col] = []
    record["is_demo"] = bool(record.get("is_demo", 0))
    return record


def insert_incident(
    analysis: dict[str, Any],
    *,
    source: str = "manual",
    is_demo: bool = False,
    reporter: str = "",
    reported_at: str | None = None,
    db_path: Path = DB_PATH,
) -> int:
    """Insert a single analyzed incident and return its row ID."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    rep_iso = (reported_at or "").strip() or now_iso
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO incidents (
                created_at, reported_at, source, is_demo, reporter, raw_text,
                vehicle_ids, locations, components, symptoms, measurements, keywords,
                category, severity, confidence, summary, suggested_action
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                rep_iso,
                source,
                1 if is_demo else 0,
                reporter.strip(),
                analysis["raw_text"].strip(),
                _serialize_list(analysis.get("vehicle_ids")),
                _serialize_list(analysis.get("locations")),
                _serialize_list(analysis.get("components")),
                _serialize_list(analysis.get("symptoms")),
                _serialize_list(analysis.get("measurements")),
                _serialize_list(analysis.get("keywords")),
                analysis["category"],
                analysis["severity"],
                float(analysis.get("confidence", 0.0)),
                analysis["summary"],
                analysis["suggested_action"],
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def insert_incidents_bulk(
    rows: list[dict[str, Any]],
    *,
    source: str = "csv",
    is_demo: bool = False,
    db_path: Path = DB_PATH,
) -> int:
    """Bulk-insert multiple analyzed incident dicts in a single transaction."""
    if not rows:
        return 0
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    payload = [
        (
            now_iso,
            (item.get("reported_at") or "").strip() or now_iso,
            (item.get("source") or "").strip() or source,
            1 if is_demo else 0,
            (item.get("reporter") or "").strip(),
            item["raw_text"].strip(),
            _serialize_list(item.get("vehicle_ids")),
            _serialize_list(item.get("locations")),
            _serialize_list(item.get("components")),
            _serialize_list(item.get("symptoms")),
            _serialize_list(item.get("measurements")),
            _serialize_list(item.get("keywords")),
            item["category"],
            item["severity"],
            float(item.get("confidence", 0.0)),
            item["summary"],
            item["suggested_action"],
        )
        for item in rows
    ]
    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO incidents (
                created_at, reported_at, source, is_demo, reporter, raw_text,
                vehicle_ids, locations, components, symptoms, measurements, keywords,
                category, severity, confidence, summary, suggested_action
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        conn.commit()
    return len(payload)


def fetch_incidents(
    *,
    categories: list[str] | None = None,
    severities: list[str] | None = None,
    include_demo: bool = True,
    limit: int | None = None,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch stored incidents ordered newest first with optional filters."""
    clauses: list[str] = []
    params: list[Any] = []

    if not include_demo:
        clauses.append("is_demo = 0")
    if categories:
        placeholders = ",".join("?" for _ in categories)
        clauses.append(f"category IN ({placeholders})")
        params.extend(categories)
    if severities:
        placeholders = ",".join("?" for _ in severities)
        clauses.append(f"severity IN ({placeholders})")
        params.extend(severities)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    limit_sql = f"LIMIT {int(limit)}" if limit else ""
    sql = (
        f"SELECT * FROM incidents {where_sql} "
        f"ORDER BY reported_at DESC, id DESC {limit_sql}"
    )

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_deserialize_row(row) for row in rows]


def fetch_incidents_df(
    *,
    categories: list[str] | None = None,
    severities: list[str] | None = None,
    include_demo: bool = True,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Return filtered incidents as a Pandas DataFrame."""
    records = fetch_incidents(
        categories=categories,
        severities=severities,
        include_demo=include_demo,
        db_path=db_path,
    )
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def count_records(db_path: Path = DB_PATH) -> dict[str, int]:
    """Return total, live, and demo record counts directly from SQLite."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN is_demo = 1 THEN 1 ELSE 0 END) AS demo_count,
                SUM(CASE WHEN is_demo = 0 THEN 1 ELSE 0 END) AS live_count
            FROM incidents
            """
        ).fetchone()
    return {
        "total": int(row["total"] or 0),
        "demo": int(row["demo_count"] or 0),
        "live": int(row["live_count"] or 0),
    }


def clear_demo_incidents(db_path: Path = DB_PATH) -> int:
    """Delete all demo records while preserving user-submitted and CSV records."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM incidents WHERE is_demo = 1")
        conn.commit()
        removed = int(cursor.rowcount)
    set_meta("demo_cleared", "1", db_path=db_path)
    return removed


def delete_incident(incident_id: int, db_path: Path = DB_PATH) -> bool:
    """Delete a single incident record by ID."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM incidents WHERE id = ?", (int(incident_id),))
        conn.commit()
        return cursor.rowcount > 0


def clear_all_incidents(db_path: Path = DB_PATH) -> int:
    """Delete every incident from the database."""
    with get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM incidents")
        conn.commit()
        removed = int(cursor.rowcount)
    set_meta("demo_cleared", "1", db_path=db_path)
    return removed
