"""CSV upload parser with automatic column detection and batch NLP ingestion."""

from __future__ import annotations

from typing import IO, Any

import pandas as pd

from src.db import insert_incidents_bulk
from src.nlp_engine import analyze_incident

TEXT_COL_CANDIDATES = [
    "report_text",
    "incident_text",
    "description",
    "report",
    "incident",
    "complaint",
    "notes",
    "details",
    "summary",
    "message",
    "text",
    "body",
    "comments",
]

REPORTER_COL_CANDIDATES = ["reporter", "driver", "technician", "author", "reported_by", "user"]
DATE_COL_CANDIDATES = ["reported_at", "timestamp", "date", "created_at", "incident_date", "time"]


def detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Auto-detect the best report text, reporter, and timestamp columns in an uploaded CSV."""
    lower_map = {str(col).strip().lower(): str(col) for col in df.columns}

    text_col = None
    for candidate in TEXT_COL_CANDIDATES:
        if candidate in lower_map:
            text_col = lower_map[candidate]
            break
    if text_col is None:
        # Partial substring fallback, then longest average string column
        for low, orig in lower_map.items():
            if any(k in low for k in ("report", "desc", "incident", "complaint", "note", "text")):
                text_col = orig
                break
    if text_col is None:
        str_cols = [c for c in df.columns if df[c].dtype == object]
        if str_cols:
            text_col = max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())

    reporter_col = next(
        (lower_map[c] for c in REPORTER_COL_CANDIDATES if c in lower_map), None
    )
    date_col = next((lower_map[c] for c in DATE_COL_CANDIDATES if c in lower_map), None)

    return {
        "text_col": text_col,
        "reporter_col": reporter_col,
        "date_col": date_col,
    }


def ingest_csv_dataframe(
    df: pd.DataFrame,
    *,
    text_col: str,
    reporter_col: str | None = None,
    date_col: str | None = None,
) -> dict[str, Any]:
    """Run every non-empty row through the NLP pipeline and save to SQLite."""
    analyzed_rows: list[dict[str, Any]] = []
    skipped = 0

    for _, row in df.iterrows():
        raw_val = row.get(text_col)
        text = "" if pd.isna(raw_val) else str(raw_val).strip()
        if not text:
            skipped += 1
            continue
        analysis = analyze_incident(text)
        if reporter_col and reporter_col in df.columns:
            rep_val = row.get(reporter_col)
            analysis["reporter"] = "" if pd.isna(rep_val) else str(rep_val).strip()
        if date_col and date_col in df.columns:
            dt_val = row.get(date_col)
            analysis["reported_at"] = "" if pd.isna(dt_val) else str(dt_val).strip()
        analyzed_rows.append(analysis)

    inserted = insert_incidents_bulk(analyzed_rows, source="csv", is_demo=False)
    return {
        "inserted": inserted,
        "skipped": skipped,
        "analyzed_preview": analyzed_rows[:5],
    }


def read_uploaded_csv(file_obj: IO[bytes]) -> pd.DataFrame:
    """Read an uploaded CSV gracefully across common encodings."""
    try:
        return pd.read_csv(file_obj)
    except UnicodeDecodeError:
        file_obj.seek(0)
        return pd.read_csv(file_obj, encoding="latin-1")
