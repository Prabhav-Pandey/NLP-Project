"""TF-IDF + Cosine Similarity semantic search across stored SQLite incidents."""

from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _build_searchable_document(record: dict[str, Any]) -> str:
    """Combine raw report text and extracted NLP metadata for richer semantic matching."""
    parts = [
        record.get("raw_text", ""),
        record.get("summary", ""),
        record.get("category", ""),
        " ".join(record.get("vehicle_ids", [])),
        " ".join(record.get("locations", [])),
        " ".join(record.get("components", [])),
        " ".join(record.get("symptoms", [])),
        " ".join(record.get("keywords", [])),
    ]
    return " ".join(p for p in parts if p)


def search_incidents(
    query: str,
    records: list[dict[str, Any]],
    *,
    top_k: int = 8,
    min_score: float = 0.03,
) -> list[dict[str, Any]]:
    """Rank stored incident records by TF-IDF cosine similarity to the query."""
    clean_query = (query or "").strip()
    if not clean_query or not records:
        return []

    corpus = [_build_searchable_document(rec) for rec in records]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    doc_matrix = vectorizer.fit_transform(corpus)
    query_vec = vectorizer.transform([clean_query])
    scores = cosine_similarity(query_vec, doc_matrix).flatten()

    query_tokens = {
        tok.lower() for tok in clean_query.split() if len(tok.strip(",.?!")) >= 3
    }

    ranked: list[dict[str, Any]] = []
    for idx in scores.argsort()[::-1]:
        score = float(scores[idx])
        if score < min_score:
            continue
        rec = dict(records[idx])
        rec["relevance_score"] = round(score * 100, 1)
        searchable_lower = corpus[idx].lower()
        rec["matched_terms"] = [
            tok for tok in sorted(query_tokens) if tok in searchable_lower
        ]
        ranked.append(rec)
        if len(ranked) >= top_k:
            break

    return ranked
