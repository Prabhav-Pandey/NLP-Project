# FleetIQ – AI-Powered Fleet Intelligence System

**FleetIQ** is a lightweight, end-to-end NLP operations platform built for **TransLogix Fleet Services** (managing 10,000+ vehicles) to transform unstructured driver complaints, technician reports, accident alerts, and customer SLA logs into structured fleet intelligence.

## Key Capabilities

- **Command Dashboard**: Dark-navy SaaS interface with dynamically calculated KPIs, Plotly issue-category & severity visualizations, frequent symptom/component analytics, and live incident feed.
- **Incident Intelligence**: Hybrid `spaCy` + `scikit-learn` NLP pipeline that extracts **Vehicle IDs**, **Locations**, **Technical Components**, **Symptoms**, **Measurements/Fault Codes**, and **Keywords**; classifies reports into 9 operational categories (`Engine`, `Battery`, `Braking`, `Tyres`, `Cooling System`, `Accident`, `Delivery Delay`, `Electrical`, `Other`); scores evidence-based severity (`Critical`, `High`, `Medium`, `Low`); and generates an executive summary + maintenance action.
- **Smart Search**: `TfidfVectorizer` + cosine similarity retrieval to surface related historical incidents even when wording differs.
- **AI Report Assistant**: Database-grounded retrieval QA interface that answers questions strictly from stored SQLite records without fabricating data.
- **Batch CSV Import & Persistent SQLite Storage**: Auto-detects report text, reporter, and timestamp columns in uploaded CSVs, runs every row through the NLP pipeline, and persists records in `fleetiq.db`. Includes an optional tagged demo dataset with one-click load/clear controls.

## Tech Stack

- **UI & Visualization**: Streamlit, Plotly, Pandas
- **NLP & Retrieval**: spaCy (`en_core_web_sm` with automatic `spacy.blank("en")` fallback), scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `cosine_similarity`)
- **Database**: SQLite (`fleetiq.db`)

## Local Setup & Launch

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

*(Note: Even if `en_core_web_sm` is not downloaded, FleetIQ automatically falls back to `spacy.blank("en")` + regex/lexicon extraction so the app still runs cleanly.)*

## Project Structure

```text
.
├── .streamlit/
│   └── config.toml           # Dark navy Streamlit theme configuration
├── data/
│   └── sample_incidents.csv  # Optional 18-row demo dataset
├── src/
│   ├── __init__.py
│   ├── assistant.py          # Database-grounded retrieval QA assistant
│   ├── csv_importer.py       # Auto-detecting CSV parser & batch NLP ingestor
│   ├── db.py                 # SQLite persistence & filtering layer
│   ├── nlp_engine.py         # Hybrid spaCy + scikit-learn NLP analyzer
│   ├── sample_data.py        # Demo dataset loader
│   └── search_engine.py      # TF-IDF + cosine similarity search
├── app.py                    # Main Streamlit entry point
├── requirements.txt
├── .gitignore
└── README.md
```
