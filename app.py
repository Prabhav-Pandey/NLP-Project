"""FleetIQ – AI-Powered Fleet Intelligence System (Streamlit Entry Point)."""

from __future__ import annotations

from collections import Counter
from html import escape
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.assistant import answer_question
from src.csv_importer import detect_columns, ingest_csv_dataframe, read_uploaded_csv
from src.db import (
    clear_all_incidents,
    clear_demo_incidents,
    count_records,
    delete_incident,
    fetch_incidents,
    init_db,
    insert_incident,
)
from src.nlp_engine import CATEGORIES, SEVERITY_LEVELS, analyze_incident
from src.sample_data import ensure_demo_seeded, load_demo_dataset
from src.search_engine import search_incidents

st.set_page_config(
    page_title="FleetIQ | AI Fleet Intelligence",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEVERITY_COLORS = {
    "Critical": "#EF4444",
    "High": "#F97316",
    "Medium": "#EAB308",
    "Low": "#22C55E",
}

CATEGORY_PALETTE = [
    "#38BDF8",
    "#818CF8",
    "#34D399",
    "#F59E0B",
    "#F472B6",
    "#60A5FA",
    "#A78BFA",
    "#FB7185",
    "#94A3B8",
]


def inject_custom_css() -> None:
    """Apply commercial dark-navy SaaS styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at top right, #0F1D38 0%, #070D1A 55%, #050914 100%);
            color: #F1F5F9;
        }

        section[data-testid="stSidebar"] {
            background: #0B1325;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        .fleetiq-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.75rem 1.25rem;
            margin-bottom: 1.25rem;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(15, 31, 61, 0.86));
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 14px;
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
        }

        .fleetiq-title {
            font-size: 1.5rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
        }

        .fleetiq-sub {
            font-size: 0.85rem;
            color: #94A3B8;
            margin: 0.15rem 0 0 0;
        }

        .fleetiq-status-pill {
            font-size: 0.78rem;
            font-weight: 600;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.3);
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            white-space: nowrap;
        }

        .kpi-card {
            background: linear-gradient(180deg, rgba(17, 28, 51, 0.95) 0%, rgba(12, 20, 38, 0.95) 100%);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
            height: 100%;
        }

        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.45rem;
        }

        .kpi-value {
            font-size: 2rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.1;
            margin-bottom: 0.35rem;
        }

        .kpi-delta {
            font-size: 0.8rem;
            color: #7DD3FC;
        }

        .panel-card {
            background: rgba(15, 23, 42, 0.86);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            margin-bottom: 0.9rem;
        }

        .badge {
            display: inline-block;
            padding: 0.18rem 0.58rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            margin-right: 0.35rem;
        }

        .badge-critical { background: rgba(239, 68, 68, 0.18); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.45); }
        .badge-high     { background: rgba(249, 115, 22, 0.18); color: #FDBA74; border: 1px solid rgba(249, 115, 22, 0.45); }
        .badge-medium   { background: rgba(234, 179, 8, 0.18);  color: #FDE047; border: 1px solid rgba(234, 179, 8, 0.45); }
        .badge-low      { background: rgba(34, 197, 94, 0.18);  color: #86EFAC; border: 1px solid rgba(34, 197, 94, 0.45); }
        .badge-cat      { background: rgba(56, 189, 248, 0.14); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.35); }
        .badge-demo     { background: rgba(167, 139, 250, 0.16); color: #DDD6FE; border: 1px solid rgba(167, 139, 250, 0.4); }

        .chip {
            display: inline-block;
            background: rgba(30, 41, 59, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.22);
            color: #E2E8F0;
            border-radius: 8px;
            padding: 0.22rem 0.55rem;
            font-size: 0.78rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }

        .incident-row {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.7rem;
        }

        .muted {
            color: #94A3B8;
            font-size: 0.83rem;
        }

        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.15);
            padding: 0.8rem 1rem;
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def severity_badge_html(severity: str) -> str:
    cls = f"badge-{severity.lower()}" if severity in SEVERITY_LEVELS else "badge-cat"
    return f'<span class="badge {cls}">{escape(severity)}</span>'


def render_chips_html(items: list[str], empty_label: str = "None detected") -> str:
    if not items:
        return f'<span class="muted">{escape(empty_label)}</span>'
    return "".join(f'<span class="chip">{escape(str(item))}</span>' for item in items)


def render_header(counts: dict[str, int]) -> None:
    st.markdown(
        f"""
        <div class="fleetiq-header">
            <div>
                <div class="fleetiq-title">FleetIQ &mdash; AI Fleet Intelligence</div>
                <div class="fleetiq-sub">TransLogix Fleet Services &bull; 10,000-Vehicle NLP Operations Center</div>
            </div>
            <div class="fleetiq-status-pill">
                SQLite Active &bull; {counts['live']} Live &bull; {counts['demo']} Demo
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="panel-card" style="text-align:center; padding: 2.2rem 1.5rem;">
            <div style="font-size:1.15rem; font-weight:700; color:#F8FAFC; margin-bottom:0.4rem;">{escape(title)}</div>
            <div class="muted" style="max-width:560px; margin:0 auto;">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_incident_card(rec: dict[str, Any], *, show_score: bool = False) -> None:
    demo_badge = (
        '<span class="badge badge-demo" title="Synthetically generated demonstration record">SYNTHETIC DEMO</span>'
        if rec.get("is_demo")
        else ""
    )
    score_badge = (
        f'<span class="badge badge-cat">Match: {rec["relevance_score"]}%</span>'
        if show_score and "relevance_score" in rec
        else ""
    )
    vehicles = ", ".join(rec.get("vehicle_ids") or []) or "Unassigned"
    locations = ", ".join(rec.get("locations") or []) or "Location N/A"
    reporter = rec.get("reporter") or rec.get("source", "manual")

    st.markdown(
        f"""
        <div class="incident-row">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.45rem;">
                <div>
                    {severity_badge_html(rec['severity'])}
                    <span class="badge badge-cat">{escape(rec['category'])}</span>
                    {demo_badge}
                    {score_badge}
                    <strong style="color:#F8FAFC; margin-left:0.3rem;">#{rec['id']} &bull; {escape(vehicles)}</strong>
                </div>
                <div class="muted">{escape(str(rec.get('reported_at', '')))} &bull; {escape(str(reporter))}</div>
            </div>
            <div style="color:#E2E8F0; font-size:0.93rem; margin-bottom:0.35rem;">{escape(rec['summary'])}</div>
            <div class="muted" style="margin-bottom:0.45rem;">
                <strong>Location:</strong> {escape(locations)} &nbsp;|&nbsp;
                <strong>Action:</strong> {escape(rec['suggested_action'])}
            </div>
            <div style="color:#94A3B8; font-size:0.82rem; font-style:italic;">"{escape(rec['raw_text'])}"</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard(records: list[dict[str, Any]], counts: dict[str, int]) -> None:
    if not records:
        render_empty_state(
            "No Incident Records Match Current View",
            "Submit an unstructured report in Incident Intelligence, upload a CSV in Data Import, or click 'Load Demo Dataset' in the sidebar to explore sample fleet telemetry.",
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            if counts["total"] == 0 and st.button("Load 250 Synthetic Demo Incidents", type="primary", use_container_width=True):
                inserted = load_demo_dataset(replace_existing_demo=False)
                st.success(f"Loaded {inserted} synthetic demo records into SQLite.")
                st.rerun()
        return

    demo_in_view = sum(1 for r in records if r.get("is_demo"))
    if demo_in_view > 0:
        st.info(
            f"Showing **{demo_in_view} synthetically generated demonstration record(s)** (tagged `SYNTHETIC DEMO`). "
            "These are simulated fleet scenarios—not actual TransLogix company data—and can be toggled or cleared in the sidebar."
        )

    total = len(records)
    critical_count = sum(1 for r in records if r["severity"] == "Critical")
    high_count = sum(1 for r in records if r["severity"] == "High")
    cat_counts = Counter(r["category"] for r in records)
    unique_vehicles = {v for r in records for v in (r.get("vehicle_ids") or [])}

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Total Incidents</div>
                <div class="kpi-value">{total}</div>
                <div class="kpi-delta">{total - demo_in_view} live &bull; {demo_in_view} demo</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        crit_pct = round((critical_count / total) * 100, 1) if total else 0.0
        st.markdown(
            f"""
            <div class="kpi-card" style="border-color: rgba(239, 68, 68, 0.35);">
                <div class="kpi-label">Critical Incidents</div>
                <div class="kpi-value" style="color:#FCA5A5;">{critical_count}</div>
                <div class="kpi-delta" style="color:#FDBA74;">{crit_pct}% of view &bull; {high_count} High</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        top_cat, top_cat_n = cat_counts.most_common(1)[0]
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Issue Categories</div>
                <div class="kpi-value">{len(cat_counts)}</div>
                <div class="kpi-delta">Top: {escape(top_cat)} ({top_cat_n})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Vehicles Flagged</div>
                <div class="kpi-value">{len(unique_vehicles)}</div>
                <div class="kpi-delta">Extracted via NLP entity parser</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)

    c_left, c_right = st.columns([1.35, 1])

    with c_left:
        st.subheader("Issue Categories Breakdown")
        cat_df = pd.DataFrame(
            [{"Category": k, "Incidents": v} for k, v in cat_counts.most_common()]
        ).sort_values("Incidents", ascending=True)
        fig_cat = px.bar(
            cat_df,
            x="Incidents",
            y="Category",
            orientation="h",
            text="Incidents",
            color="Category",
            color_discrete_sequence=CATEGORY_PALETTE,
        )
        fig_cat.update_layout(
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
            margin=dict(l=10, r=20, t=10, b=10),
            height=330,
            xaxis=dict(gridcolor="rgba(148,163,184,0.12)", title=""),
            yaxis=dict(title=""),
        )
        fig_cat.update_traces(textposition="outside")
        st.plotly_chart(fig_cat, use_container_width=True)

    with c_right:
        st.subheader("Severity Distribution")
        sev_counts = Counter(r["severity"] for r in records)
        ordered_sev = [s for s in SEVERITY_LEVELS if sev_counts[s] > 0]
        fig_sev = go.Figure(
            data=[
                go.Pie(
                    labels=ordered_sev,
                    values=[sev_counts[s] for s in ordered_sev],
                    hole=0.58,
                    marker=dict(
                        colors=[SEVERITY_COLORS[s] for s in ordered_sev],
                        line=dict(color="#070D1A", width=2),
                    ),
                    textinfo="label+percent",
                    textfont=dict(color="#F8FAFC", size=12),
                )
            ]
        )
        fig_sev.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
            margin=dict(l=10, r=10, t=10, b=10),
            height=330,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_sev, use_container_width=True)

    p_left, p_right = st.columns([1, 1])

    with p_left:
        st.subheader("Most Frequent Problems (Symptoms)")
        sym_counts = Counter(
            s.lower() for r in records for s in (r.get("symptoms") or [])
        )
        if sym_counts:
            sym_df = pd.DataFrame(
                [{"Symptom": k.title(), "Frequency": v} for k, v in sym_counts.most_common(8)]
            ).sort_values("Frequency", ascending=True)
            fig_sym = px.bar(
                sym_df,
                x="Frequency",
                y="Symptom",
                orientation="h",
                text="Frequency",
                color_discrete_sequence=["#38BDF8"],
            )
            fig_sym.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0"),
                margin=dict(l=10, r=20, t=10, b=10),
                height=300,
                xaxis=dict(gridcolor="rgba(148,163,184,0.12)", title=""),
                yaxis=dict(title=""),
            )
            fig_sym.update_traces(textposition="outside")
            st.plotly_chart(fig_sym, use_container_width=True)
        else:
            st.info("No recurring symptom phrases extracted in the current selection yet.")

    with p_right:
        st.subheader("Top Affected Technical Components")
        comp_counts = Counter(
            c.lower() for r in records for c in (r.get("components") or [])
        )
        if comp_counts:
            comp_df = pd.DataFrame(
                [{"Component": k.title(), "Mentions": v} for k, v in comp_counts.most_common(8)]
            ).sort_values("Mentions", ascending=True)
            fig_comp = px.bar(
                comp_df,
                x="Mentions",
                y="Component",
                orientation="h",
                text="Mentions",
                color_discrete_sequence=["#818CF8"],
            )
            fig_comp.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0"),
                margin=dict(l=10, r=20, t=10, b=10),
                height=300,
                xaxis=dict(gridcolor="rgba(148,163,184,0.12)", title=""),
                yaxis=dict(title=""),
            )
            fig_comp.update_traces(textposition="outside")
            st.plotly_chart(fig_comp, use_container_width=True)
        else:
            st.info("No technical components extracted in the current selection yet.")

    st.subheader("Recent Incidents")
    for rec in records[:6]:
        render_incident_card(rec)


def render_incident_intelligence() -> None:
    st.subheader("Submit & Analyze Unstructured Incident Report")
    st.caption(
        "Enter driver complaints, roadside technician logs, accident alerts, or customer SLA complaints. "
        "FleetIQ extracts entities, classifies the issue, scores severity, generates a summary and action plan, and persists to SQLite."
    )

    examples = {
        "Engine Overheating Example": (
            "Driver reports TLX-4821 losing power on I-80 near Milepost 112 outside Omaha. "
            "Coolant temperature spiked to 116C with white steam from the radiator hose and fault code P0217."
        ),
        "Brake Failure Example": (
            "Unit TLX-7105 experienced spongy brake pedal and air pressure drop to 44 PSI descending grade near Denver Yard. "
            "Rear caliper seal leaking and ABS warning lamp illuminated."
        ),
        "Electrical / Battery Example": (
            "TLX-3094 failed to crank at Chicago Hub. AGM battery resting voltage measured 10.3V with terminal corrosion "
            "and flickering dashboard cluster."
        ),
    }

    ex_cols = st.columns(3)
    for col, (label, sample_txt) in zip(ex_cols, examples.items()):
        with col:
            if st.button(label, use_container_width=True):
                st.session_state["incident_draft"] = sample_txt

    with st.form("incident_submit_form", clear_on_submit=False):
        raw_text = st.text_area(
            "Incident Report Text",
            value=st.session_state.get("incident_draft", ""),
            height=135,
            placeholder="e.g., Vehicle TLX-1042 had a front steer tyre blowout at 65 mph near Dallas Depot (0 PSI)...",
        )
        c1, c2 = st.columns(2)
        with c1:
            reporter = st.text_input("Reporter / Source (optional)", placeholder="e.g., Driver J. Morales / Tech Bay 4")
        with c2:
            reported_at = st.text_input("Incident Timestamp (optional)", placeholder="Leave blank for current UTC time")

        submitted = st.form_submit_button("Analyze & Save to SQLite", type="primary", use_container_width=True)

    if submitted:
        if not raw_text.strip():
            st.warning("Please enter an incident report before submitting.")
            return
        analysis = analyze_incident(raw_text)
        new_id = insert_incident(
            analysis,
            source="manual",
            is_demo=False,
            reporter=reporter,
            reported_at=reported_at or None,
        )
        st.session_state["last_analysis"] = {"id": new_id, **analysis}
        st.session_state["incident_draft"] = ""
        st.success(f"Incident #{new_id} analyzed and saved permanently to SQLite.")

    result = st.session_state.get("last_analysis")
    if result:
        st.markdown("### Extracted Fleet Intelligence")
        st.markdown(
            f"""
            <div class="panel-card">
                <div style="margin-bottom:0.65rem;">
                    {severity_badge_html(result['severity'])}
                    <span class="badge badge-cat">{escape(result['category'])} ({int(result['confidence'] * 100)}% confidence)</span>
                    <span class="muted">Saved Record ID: #{result['id']}</span>
                </div>
                <div style="font-size:1rem; font-weight:600; color:#F8FAFC; margin-bottom:0.45rem;">
                    {escape(result['summary'])}
                </div>
                <div style="color:#7DD3FC; font-size:0.9rem;">
                    <strong>Suggested Maintenance Action:</strong> {escape(result['suggested_action'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        e1, e2, e3 = st.columns(3)
        with e1:
            st.markdown(f"**Vehicle IDs**<br>{render_chips_html(result['vehicle_ids'])}", unsafe_allow_html=True)
            st.markdown(f"<br>**Locations**<br>{render_chips_html(result['locations'])}", unsafe_allow_html=True)
        with e2:
            st.markdown(f"**Technical Components**<br>{render_chips_html(result['components'])}", unsafe_allow_html=True)
            st.markdown(f"<br>**Symptoms**<br>{render_chips_html(result['symptoms'])}", unsafe_allow_html=True)
        with e3:
            st.markdown(f"**Measurements & Codes**<br>{render_chips_html(result['measurements'])}", unsafe_allow_html=True)
            st.markdown(f"<br>**Important Keywords**<br>{render_chips_html(result['keywords'])}", unsafe_allow_html=True)


def render_smart_search(records: list[dict[str, Any]]) -> None:
    st.subheader("Smart Semantic Incident Search")
    st.caption(
        "Uses TF-IDF vectorisation and cosine similarity across stored SQLite reports and extracted entities "
        "to retrieve related incidents even when phrasing differs."
    )

    if not records:
        render_empty_state(
            "No Records Available to Search",
            "Add incident reports, import a CSV, or load the optional demo dataset first.",
        )
        return

    c1, c2 = st.columns([4, 1])
    with c1:
        query = st.text_input(
            "Search query",
            placeholder="Try: 'engine running too hot with steam', 'truck won't start cold morning', 'air pressure brake loss'",
            label_visibility="collapsed",
        )
    with c2:
        top_k = st.number_input("Max results", min_value=1, max_value=25, value=8, step=1)

    st.caption("Quick queries: `radiator steam hot engine` · `brake pedal air drop` · `dead battery won't crank` · `late cold chain delivery`")

    if query.strip():
        matches = search_incidents(query, records, top_k=int(top_k), min_score=0.02)
        if not matches:
            st.info("No historical incidents scored above the similarity threshold for this query.")
        else:
            st.success(f"Found {len(matches)} related incident(s) ranked by TF-IDF cosine similarity.")
            for rec in matches:
                if rec.get("matched_terms"):
                    st.caption(f"Matched tokens: {', '.join(rec['matched_terms'])}")
                render_incident_card(rec, show_score=True)
    else:
        st.info(f"Ready to search across {len(records)} stored incident record(s). Enter a phrase above.")


def render_ai_assistant(records: list[dict[str, Any]]) -> None:
    st.subheader("AI Report Assistant (Database-Grounded)")
    st.caption(
        "Ask natural-language questions about frequent failures, specific vehicles, critical alerts, or maintenance actions. "
        "All answers are computed strictly from live SQLite records—never fabricated."
    )

    if "assistant_history" not in st.session_state:
        st.session_state["assistant_history"] = []

    starter_questions = [
        "What are the most frequent failures?",
        "Show all critical incidents",
        "Summarize recent incidents",
        "What braking maintenance is needed?",
        "What happened to TLX-BLR-1042?",
    ]
    cols = st.columns(len(starter_questions))
    selected_prompt = None
    for col, q in zip(cols, starter_questions):
        with col:
            if st.button(q, use_container_width=True):
                selected_prompt = q

    for turn in st.session_state["assistant_history"]:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            if turn.get("evidence"):
                with st.expander(f"View {len(turn['evidence'])} supporting database record(s)"):
                    for rec in turn["evidence"]:
                        render_incident_card(rec)

    user_q = st.chat_input("Ask FleetIQ about stored incidents, vehicles, or maintenance...")
    prompt = selected_prompt or user_q

    if prompt:
        result = answer_question(prompt, records)
        st.session_state["assistant_history"].append(
            {
                "question": prompt,
                "answer": result["answer"],
                "evidence": result["evidence"],
            }
        )
        st.rerun()


def render_data_import(all_records: list[dict[str, Any]], counts: dict[str, int]) -> None:
    st.subheader("Batch CSV Import & SQLite Storage")

    uploaded = st.file_uploader("Upload Fleet Incident CSV", type=["csv"])
    if uploaded is not None:
        df = read_uploaded_csv(uploaded)
        if df.empty:
            st.warning("Uploaded CSV has no rows.")
        else:
            detected = detect_columns(df)
            cols_list = list(df.columns)
            st.markdown(f"**Detected {len(df)} rows** across columns: `{', '.join(map(str, cols_list))}`")

            c1, c2, c3 = st.columns(3)
            with c1:
                default_idx = cols_list.index(detected["text_col"]) if detected["text_col"] in cols_list else 0
                text_col = st.selectbox("Report Text Column (auto-detected)", cols_list, index=default_idx)
            with c2:
                rep_options = ["(None)"] + cols_list
                rep_idx = rep_options.index(detected["reporter_col"]) if detected["reporter_col"] in rep_options else 0
                rep_col = st.selectbox("Reporter Column", rep_options, index=rep_idx)
            with c3:
                dt_options = ["(None)"] + cols_list
                dt_idx = dt_options.index(detected["date_col"]) if detected["date_col"] in dt_options else 0
                dt_col = st.selectbox("Timestamp Column", dt_options, index=dt_idx)

            st.dataframe(df.head(5), use_container_width=True)

            if st.button("Process Through NLP Pipeline & Save to SQLite", type="primary"):
                with st.spinner("Running spaCy + scikit-learn NLP pipeline on CSV rows..."):
                    stats = ingest_csv_dataframe(
                        df,
                        text_col=text_col,
                        reporter_col=None if rep_col == "(None)" else rep_col,
                        date_col=None if dt_col == "(None)" else dt_col,
                    )
                st.success(
                    f"Imported {stats['inserted']} incident(s) into SQLite "
                    f"(skipped {stats['skipped']} empty rows)."
                )
                st.rerun()

    st.divider()
    st.subheader(f"Stored SQLite Records ({counts['total']} total: {counts['live']} live, {counts['demo']} demo)")

    if not all_records:
        render_empty_state(
            "SQLite Database is Empty",
            "Upload a CSV above, submit a report in Incident Intelligence, or load demo data from the sidebar.",
        )
        return

    table_df = pd.DataFrame(
        [
            {
                "ID": r["id"],
                "Timestamp": r["reported_at"],
                "Type": "DEMO" if r["is_demo"] else r["source"].upper(),
                "Category": r["category"],
                "Severity": r["severity"],
                "Vehicles": ", ".join(r["vehicle_ids"]),
                "Locations": ", ".join(r["locations"]),
                "Summary": r["summary"],
            }
            for r in all_records
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    m1, m2, m3 = st.columns([1.2, 1, 1])
    with m1:
        csv_export = table_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export Filtered Records (CSV)",
            data=csv_export,
            file_name="fleetiq_incidents_export.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with m2:
        del_id = st.number_input("Delete record ID", min_value=1, step=1, value=int(all_records[0]["id"]))
        if st.button("Delete Selected ID", use_container_width=True):
            if delete_incident(int(del_id)):
                st.success(f"Deleted incident #{int(del_id)}.")
                st.rerun()
            else:
                st.warning(f"Record #{int(del_id)} not found.")
    with m3:
        if counts["demo"] > 0 and st.button("Clear All Demo Records", use_container_width=True):
            removed = clear_demo_incidents()
            st.success(f"Cleared {removed} demo record(s).")
            st.rerun()
        if st.button("Reset Entire Database", use_container_width=True):
            removed = clear_all_incidents()
            st.warning(f"Deleted all {removed} record(s) from SQLite.")
            st.rerun()


def main() -> None:
    init_db()
    ensure_demo_seeded()
    inject_custom_css()

    counts = count_records()

    with st.sidebar:
        st.markdown("### 🚛 FleetIQ Navigation")
        page = st.radio(
            "Navigation",
            [
                "Command Dashboard",
                "Incident Intelligence",
                "Smart Search",
                "AI Report Assistant",
                "Data Import & Storage",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### 🎯 Global Filters")
        selected_severities = st.multiselect(
            "Severity",
            SEVERITY_LEVELS,
            default=SEVERITY_LEVELS,
        )
        selected_categories = st.multiselect(
            "Issue Category",
            CATEGORIES,
            default=CATEGORIES,
        )
        include_demo = st.toggle(
            f"Include Demo Records ({counts['demo']})",
            value=True,
        )

        st.divider()
        st.markdown("### 🧪 Synthetic Demo Controls")
        st.caption(
            "Synthetically generated demonstration dataset (not actual TransLogix company data), "
            "tagged as [SYNTHETIC DEMO]."
        )
        if st.button("Load / Refresh Synthetic Demo (250)", use_container_width=True):
            inserted = load_demo_dataset(replace_existing_demo=True)
            st.success(f"Loaded {inserted} synthetic demo records.")
            st.rerun()
        if counts["demo"] > 0 and st.button("Clear Demo Records", use_container_width=True):
            removed = clear_demo_incidents()
            st.success(f"Removed {removed} synthetic demo records.")
            st.rerun()

    render_header(counts)

    filtered_records = fetch_incidents(
        categories=selected_categories if selected_categories else None,
        severities=selected_severities if selected_severities else None,
        include_demo=include_demo,
    )
    # If user cleared all checkboxes in a multiselect, reflect empty filter explicitly
    if not selected_severities or not selected_categories:
        filtered_records = []

    if page == "Command Dashboard":
        render_dashboard(filtered_records, counts)
    elif page == "Incident Intelligence":
        render_incident_intelligence()
    elif page == "Smart Search":
        render_smart_search(filtered_records)
    elif page == "AI Report Assistant":
        render_ai_assistant(filtered_records)
    elif page == "Data Import & Storage":
        render_data_import(filtered_records, counts)


if __name__ == "__main__":
    main()
