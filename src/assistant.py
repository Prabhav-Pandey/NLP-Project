"""Retrieval-based AI Report Assistant strictly grounded in SQLite incident records."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from src.nlp_engine import CATEGORIES, VEHICLE_RE
from src.search_engine import search_incidents

CATEGORY_SYNONYMS: dict[str, str] = {
    "engine": "Engine",
    "battery": "Battery",
    "braking": "Braking",
    "brake": "Braking",
    "brakes": "Braking",
    "tyres": "Tyres",
    "tyre": "Tyres",
    "tire": "Tyres",
    "tires": "Tyres",
    "cooling": "Cooling System",
    "coolant": "Cooling System",
    "radiator": "Cooling System",
    "overheating": "Cooling System",
    "accident": "Accident",
    "collision": "Accident",
    "crash": "Accident",
    "delay": "Delivery Delay",
    "delayed": "Delivery Delay",
    "late": "Delivery Delay",
    "sla": "Delivery Delay",
    "electrical": "Electrical",
    "wiring": "Electrical",
    "alternator": "Electrical",
    "other": "Other",
}


def _detect_requested_category(q_lower: str) -> str | None:
    for cat in CATEGORIES:
        if cat.lower() in q_lower:
            return cat
    for token, cat in CATEGORY_SYNONYMS.items():
        if re.search(rf"\b{re.escape(token)}\b", q_lower):
            return cat
    return None


def _format_record_bullet(rec: dict[str, Any], include_action: bool = False) -> str:
    tag = " [DEMO]" if rec.get("is_demo") else ""
    vehicles = ", ".join(rec.get("vehicle_ids") or []) or "Unassigned"
    locs = ", ".join(rec.get("locations") or []) or "Location N/A"
    line = (
        f"- **#{rec['id']}{tag}** ({rec.get('reported_at', 'N/A')}) | "
        f"**{rec['severity']}** · *{rec['category']}* | Vehicle: `{vehicles}` | {locs}\n"
        f"  {rec['summary']}"
    )
    if include_action:
        line += f"\n  *Suggested Action:* {rec['suggested_action']}"
    return line


def answer_question(question: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Generate a grounded, non-fabricated answer strictly from stored database records."""
    clean_q = (question or "").strip()
    if not clean_q:
        return {
            "answer": "Please enter a question about your fleet incidents, vehicles, categories, or maintenance actions.",
            "evidence": [],
        }

    if not records:
        return {
            "answer": (
                "Insufficient data: there are currently **0 incident records** matching your active filters in SQLite. "
                "Submit an incident, upload a CSV file, or load the optional demo dataset from the sidebar to query real records."
            ),
            "evidence": [],
        }

    q_lower = clean_q.lower()
    total = len(records)
    demo_count = sum(1 for r in records if r.get("is_demo"))
    live_count = total - demo_count

    # 1. Check if the user asked about specific Vehicle IDs
    mentioned_vehicles = [m.group(0).upper() for m in VEHICLE_RE.finditer(clean_q)]
    if mentioned_vehicles:
        matched = [
            r
            for r in records
            if any(
                mv in [v.upper() for v in r.get("vehicle_ids", [])]
                or mv.lower() in r.get("raw_text", "").lower()
                for mv in mentioned_vehicles
            )
        ]
        if not matched:
            return {
                "answer": (
                    f"No stored incidents found for **{', '.join(mentioned_vehicles)}** across the "
                    f"{total} active database record(s). Please verify the vehicle ID or adjust sidebar filters."
                ),
                "evidence": [],
            }
        sev_counts = Counter(r["severity"] for r in matched)
        cat_counts = Counter(r["category"] for r in matched)
        bullets = "\n".join(_format_record_bullet(r, include_action=True) for r in matched[:5])
        return {
            "answer": (
                f"Found **{len(matched)}** stored incident(s) for **{', '.join(mentioned_vehicles)}** "
                f"(Categories: {', '.join(f'{k} ({v})' for k, v in cat_counts.most_common())}; "
                f"Severities: {', '.join(f'{k} ({v})' for k, v in sev_counts.items())}):\n\n{bullets}"
            ),
            "evidence": matched[:5],
        }

    # 2. Frequent failures / top problems / overview statistics
    if any(
        kw in q_lower
        for kw in [
            "frequent", "common", "most", "top", "trend", "breakdown",
            "overview", "summary", "how many", "count", "statistics", "stats",
        ]
    ):
        cat_counts = Counter(r["category"] for r in records)
        sev_counts = Counter(r["severity"] for r in records)
        symptom_counts = Counter(
            s.lower() for r in records for s in (r.get("symptoms") or [])
        )
        comp_counts = Counter(
            c.lower() for r in records for c in (r.get("components") or [])
        )
        veh_counts = Counter(
            v for r in records for v in (r.get("vehicle_ids") or [])
        )

        top_cats = ", ".join(f"**{k}** ({v})" for k, v in cat_counts.most_common(5))
        sev_str = ", ".join(
            f"**{s}** ({sev_counts[s]})"
            for s in ["Critical", "High", "Medium", "Low"]
            if sev_counts[s] > 0
        )
        top_sym = (
            ", ".join(f"`{k}` ({v})" for k, v in symptom_counts.most_common(5))
            or "No extracted symptoms yet"
        )
        top_comp = (
            ", ".join(f"`{k}` ({v})" for k, v in comp_counts.most_common(5))
            or "No extracted components yet"
        )
        top_veh = (
            ", ".join(f"`{k}` ({v})" for k, v in veh_counts.most_common(5))
            or "No vehicle IDs extracted"
        )
        top_evidence = [
            r for r in records if r["category"] == cat_counts.most_common(1)[0][0]
        ][:4]
        return {
            "answer": (
                f"Based on **{total} stored database record(s)** "
                f"({live_count} live, {demo_count} demo):\n\n"
                f"- **Top Issue Categories:** {top_cats}\n"
                f"- **Severity Distribution:** {sev_str}\n"
                f"- **Most Frequent Symptoms:** {top_sym}\n"
                f"- **Most Affected Components:** {top_comp}\n"
                f"- **Vehicles With Most Reports:** {top_veh}"
            ),
            "evidence": top_evidence,
        }

    # 3. Critical or recent incident queries
    if any(kw in q_lower for kw in ["critical", "urgent", "severe", "emergency"]):
        critical = [r for r in records if r["severity"] == "Critical"]
        if not critical:
            return {
                "answer": f"There are **0 Critical** incidents among the {total} active database record(s).",
                "evidence": [],
            }
        bullets = "\n".join(_format_record_bullet(r, include_action=True) for r in critical[:6])
        return {
            "answer": (
                f"Found **{len(critical)} Critical** incident(s) out of {total} total records. "
                f"Showing the most recent {min(len(critical), 6)}:\n\n{bullets}"
            ),
            "evidence": critical[:6],
        }

    if any(kw in q_lower for kw in ["recent", "latest", "newest", "last"]):
        recent = records[:5]
        bullets = "\n".join(_format_record_bullet(r, include_action=False) for r in recent)
        return {
            "answer": (
                f"Here are the **{len(recent)} most recent** incidents from the {total} stored record(s):\n\n{bullets}"
            ),
            "evidence": recent,
        }

    # 4. Category or maintenance action queries
    req_cat = _detect_requested_category(q_lower)
    wants_maintenance = any(
        kw in q_lower for kw in ["maintenance", "action", "fix", "repair", "recommend", "do about"]
    )
    if req_cat:
        cat_matches = [r for r in records if r["category"] == req_cat]
        if not cat_matches:
            return {
                "answer": (
                    f"Insufficient data for **{req_cat}**: 0 records in the current database are classified under `{req_cat}`."
                ),
                "evidence": [],
            }
        sev_counts = Counter(r["severity"] for r in cat_matches)
        bullets = "\n".join(
            _format_record_bullet(r, include_action=True) for r in cat_matches[:5]
        )
        return {
            "answer": (
                f"Found **{len(cat_matches)} {req_cat}** incident(s) "
                f"({', '.join(f'{k}: {v}' for k, v in sev_counts.items())}):\n\n{bullets}"
            ),
            "evidence": cat_matches[:5],
        }

    # 5. Semantic TF-IDF retrieval fallback over all stored records
    semantic_hits = search_incidents(clean_q, records, top_k=5, min_score=0.05)
    if not semantic_hits:
        return {
            "answer": (
                f"Insufficient matching data in the **{total}** stored incident(s) to answer "
                f"*\"{clean_q}\"* reliably. Try rephrasing with vehicle IDs, components (e.g., brakes, coolant, battery), "
                "or load/import more incident records."
            ),
            "evidence": [],
        }

    bullets = "\n".join(
        _format_record_bullet(r, include_action=wants_maintenance)
        + f"\n  *Match Confidence:* {r['relevance_score']}%"
        for r in semantic_hits
    )
    return {
        "answer": (
            f"Retrieved **{len(semantic_hits)} relevant record(s)** from SQLite matching your query:\n\n{bullets}"
        ),
        "evidence": semantic_hits,
    }
