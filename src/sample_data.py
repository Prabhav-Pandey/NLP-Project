"""Optional synthetic demonstration dataset loader for FleetIQ."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.db import (
    clear_demo_incidents,
    count_records,
    get_meta,
    insert_incidents_bulk,
    set_meta,
)
from src.nlp_engine import analyze_incident

SAMPLE_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_incidents.csv"


def load_demo_dataset(*, replace_existing_demo: bool = True) -> int:
    """Process the synthetic sample CSV through the NLP pipeline and store with is_demo=1."""
    if not SAMPLE_CSV_PATH.exists():
        return 0
    if replace_existing_demo:
        clear_demo_incidents()
    else:
        counts = count_records()
        if counts["demo"] > 0:
            return 0

    df = pd.read_csv(SAMPLE_CSV_PATH)
    analyzed_rows: list[dict] = []
    for _, row in df.iterrows():
        text = str(row.get("report_text", "")).strip()
        if not text:
            continue
        analysis = analyze_incident(text)
        analysis["reporter"] = str(row.get("reporter", "")).strip()
        analysis["reported_at"] = str(row.get("reported_at", "")).strip()
        src_val = str(row.get("source", "demo")).strip()
        analysis["source"] = src_val if src_val and src_val != "nan" else "demo"
        analyzed_rows.append(analysis)

    inserted = insert_incidents_bulk(analyzed_rows, source="demo", is_demo=True)
    set_meta("demo_seeded", "1")
    set_meta("demo_cleared", "0")
    return inserted


def ensure_demo_seeded() -> int:
    """Seed synthetic demo data once on first startup without duplicating across restarts."""
    counts = count_records()
    if counts["demo"] > 0 or counts["total"] > 0:
        return 0
    if get_meta("demo_cleared") == "1" or get_meta("demo_seeded") == "1":
        return 0
    return load_demo_dataset(replace_existing_demo=False)
