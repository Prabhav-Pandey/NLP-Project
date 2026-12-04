"""Lightweight hybrid NLP pipeline for FleetIQ incident intelligence."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Any

import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

CATEGORIES = [
    "Engine",
    "Battery",
    "Braking",
    "Tyres",
    "Cooling System",
    "Accident",
    "Delivery Delay",
    "Electrical",
    "Other",
]

SEVERITY_LEVELS = ["Critical", "High", "Medium", "Low"]

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "Engine": [
        "engine", "piston", "cylinder", "crankshaft", "camshaft", "oil pressure",
        "misfire", "knocking", "stalled", "stalling", "surging", "idle", "rpm",
        "turbo", "turbocharger", "fuel injector", "fuel pump", "diesel", "exhaust",
        "black smoke", "check engine", "p0300", "power loss", "loss of power",
        "timing belt", "valve", "head gasket",
    ],
    "Battery": [
        "battery", "battery bank", "agm battery", "failed to crank", "won't start",
        "no crank", "dead battery", "jump start", "terminal corrosion", "battery terminal",
        "parasitic draw", "charging", "cold soak", "10.4v", "11.1v", "starter battery",
    ],
    "Braking": [
        "brake", "brakes", "braking", "brake pad", "brake pads", "caliper", "rotor",
        "drum", "air brake", "brake line", "brake pedal", "spongy", "abs",
        "runaway ramp", "brake failure", "stopping distance", "air pressure drop",
        "slack adjuster", "brake fluid",
    ],
    "Tyres": [
        "tyre", "tyres", "tire", "tires", "steer tyre", "steer tire", "dual tyre",
        "blowout", "puncture", "flat", "tread separation", "sidewall", "bulge",
        "losing air", "wheel", "rim", "lug nut", "alignment", "retread",
    ],
    "Cooling System": [
        "coolant", "cooling", "radiator", "radiator hose", "water pump", "thermostat",
        "antifreeze", "overheating", "overheated", "steam", "fan clutch",
        "coolant leak", "reservoir", "radiator fan", "heat exchanger",
        "temperature gauge", "red zone", "coolant began boiling", "boiling",
        "engine heat", "normal operating range", "engine temperature",
    ],
    "Accident": [
        "accident", "collision", "crash", "rear-end", "sideswipe", "rollover",
        "impact", "hit", "struck", "bollard", "guardrail", "police report",
        "airbag", "bumper damage", "frame rail", "fender", "injury", "tow",
    ],
    "Delivery Delay": [
        "delay", "delayed", "late", "sla", "missed window", "shipment", "freight",
        "delivery", "detour", "congestion", "dock", "bottleneck", "eta",
        "customer complaint", "cold-chain", "rescheduled", "late arrival",
    ],
    "Electrical": [
        "electrical", "wiring", "wiring harness", "short circuit", "alternator",
        "voltage regulator", "fuse", "relay", "headlight", "tail light", "flickering",
        "dashboard cluster", "starter motor", "sensor", "ecu", "inverter", "wiper motor",
    ],
    "Other": [
        "hvac", "cabin", "seat", "mirror", "windshield", "door latch", "cargo strap",
        "liftgate", "air conditioning", "comfort", "inspection", "routine", "cleaning",
    ],
}

COMPONENT_PHRASES = sorted(
    {
        "radiator hose", "radiator fan clutch", "radiator", "water pump", "thermostat",
        "coolant reservoir", "brake pads", "brake pad", "caliper seal", "caliper",
        "air brake line", "brake line", "brake pedal", "brake rotor", "abs module",
        "steer tyre", "steer tire", "dual tyre", "dual tire", "sidewall", "wheel rim",
        "battery bank", "agm battery", "battery terminal", "positive clamp", "battery",
        "alternator belt", "alternator", "voltage regulator", "wiring harness",
        "tail lights", "headlights", "dashboard cluster", "starter motor", "inverter",
        "fuel injector", "fuel pump", "oil pump", "turbocharger", "exhaust",
        "engine block", "engine", "transmission", "clutch", "differential", "rear axle",
        "bumper", "frame rail", "mirror housing", "fender", "airbag", "wiper motor",
        "hvac blower fan", "blower fan", "windshield", "liftgate",
    },
    key=len,
    reverse=True,
)

SYMPTOM_PHRASES = sorted(
    {
        "overheating", "overheated", "spongy brake pedal", "grinding noise",
        "failed to crank", "no crank", "terminal corrosion", "tread separation",
        "blowout", "losing air", "puncture", "flat tyre", "flat tire",
        "coolant leak", "oil leak", "leaking", "white steam", "black exhaust smoke",
        "exhaust smoke", "engine knocking", "knocking", "loss of power", "stalled",
        "idle surging", "surging", "short circuit", "flickering", "intermittent",
        "parasitic draw", "air pressure drop", "brake failure", "rear-end collision",
        "sideswipe collision", "collision", "bumper damage", "bent frame rail",
        "cracked", "dented", "frayed", "seized", "delayed", "missed sla",
        "warning light illuminated", "warning light", "warning lamp", "noisy",
        "crossed the red zone", "unusual engine heat", "coolant began boiling",
        "exceeded its normal operating range", "boiling", "engine heat",
    },
    key=len,
    reverse=True,
)

SUGGESTED_ACTIONS: dict[str, dict[str, str]] = {
    "Engine": {
        "Critical": "Immobilize vehicle immediately, dispatch tow to nearest heavy-duty bay, and perform compression, oil pressure, and OBD/J1939 fault diagnostics.",
        "High": "Restrict route assignment, scan ECU fault codes, inspect fuel injection/lubrication circuit, and test under load before return to service.",
        "Medium": "Schedule engine diagnostic inspection at next hub check-in; verify fluid levels, filters, and idle stability.",
        "Low": "Log observation in preventive maintenance queue for inspection at upcoming scheduled service.",
    },
    "Battery": {
        "Critical": "Dispatch mobile jump/replacement unit, load-test battery bank, inspect starter cables, and check alternator charging output.",
        "High": "Clean corroded terminals, run overnight parasitic-draw test, and replace weak AGM cells before next dispatch.",
        "Medium": "Test battery state-of-health and charging voltage at depot turnaround.",
        "Low": "Verify terminal tightness and resting voltage during routine PM check.",
    },
    "Braking": {
        "Critical": "OUT-OF-SERVICE IMMEDIATELY: Do not drive vehicle. Tow to certified brake bay to repair air/hydraulic lines, inspect calipers, and pressure-test system.",
        "High": "Hold vehicle at depot; measure pad/shoe thickness, inspect calipers/seals for leaks, and bleed or recharge brake lines.",
        "Medium": "Schedule brake pad, rotor, and slack-adjuster inspection prior to next long-haul dispatch.",
        "Low": "Record brake wear note for next preventive maintenance interval.",
    },
    "Tyres": {
        "Critical": "Immobilize unit safely; dispatch roadside tyre service for immediate replacement and inspect wheel bearings/rim integrity.",
        "High": "Remove embedded debris or replace compromised tyre, verify axle-pair tread depth, and restore PSI to OEM spec.",
        "Medium": "Inspect tyre pressure, sidewall condition, and wheel alignment at depot.",
        "Low": "Top up tyre pressure and record tread depth in fleet log.",
    },
    "Cooling System": {
        "Critical": "Shut down engine immediately to prevent head-gasket failure; tow to bay, pressure-test cooling loop, and replace burst hoses/pump.",
        "High": "Inspect water pump, fan clutch, radiator core, and hose clamps; pressure-test system and refill OEM coolant.",
        "Medium": "Check coolant concentration, reservoir cap seal, and thermostat operation at next depot stop.",
        "Low": "Monitor coolant temperature trend and top off reservoir during scheduled check.",
    },
    "Accident": {
        "Critical": "Ensure driver safety and emergency response; secure police/incident report, preserve telematics/dashcam logs, and tow for structural frame inspection.",
        "High": "Ground vehicle for safety & structural inspection, log insurance/safety claim, and review driver dashcam telemetry.",
        "Medium": "Document damage photos, inspect body/lights for roadworthiness, and schedule body-shop repair.",
        "Low": "Log minor cosmetic incident in safety portal and schedule touch-up at convenience.",
    },
    "Delivery Delay": {
        "Critical": "Escalate immediately to Dispatch Lead and Account Manager; arrange cross-dock transfer or relief tractor and notify customer of revised ETA.",
        "High": "Notify customer support with updated ETA, review route/dock bottleneck, and rebalance downstream stops.",
        "Medium": "Log delay root cause in dispatch analytics and adjust dock scheduling buffer.",
        "Low": "Record minor schedule variance for weekly SLA review.",
    },
    "Electrical": {
        "Critical": "Isolate battery disconnect if short-circuit/smoke risk exists; trace harness fault and verify all safety lighting/ABS circuits.",
        "High": "Inspect wiring harness, alternator belt, voltage regulator, and fuses; clear intermittent ABS/lighting faults before dispatch.",
        "Medium": "Run multimeter load test on charging system and secure loose connectors at depot.",
        "Low": "Schedule minor cab electrical/accessory repair during next PM slot.",
    },
    "Other": {
        "Critical": "Hold vehicle until safety officer verifies roadworthiness and clears operational hazard.",
        "High": "Assign technician to inspect reported issue before next scheduled departure.",
        "Medium": "Queue repair ticket for next depot turnaround window.",
        "Low": "Add to routine preventive maintenance checklist.",
    },
}

TRAINING_SEEDS: list[tuple[str, str]] = [
    ("engine overheating knocking stalling oil pressure warning light misfire fault code black smoke", "Engine"),
    ("truck stalled at intersection rough idle rpm surging diesel fuel injector turbo power loss", "Engine"),
    ("engine check light P0300 cylinder misfire piston noise valve cover leak", "Engine"),
    ("vehicle failed to crank dead battery low voltage 10.4V terminal corrosion jump start", "Battery"),
    ("agm battery bank drained overnight cold soak parasitic draw weak starter battery", "Battery"),
    ("won't start in yard battery voltage dropped below 11V needs jump", "Battery"),
    ("spongy brake pedal grinding noise worn brake pads leaking caliper seal air brake line ruptured", "Braking"),
    ("complete brake failure air pressure drop descending grade runaway ramp abs warning", "Braking"),
    ("brakes squealing stopping distance increased rotor cracked slack adjuster", "Braking"),
    ("front steer tyre blowout tread separation 0 psi flat tire roadside replacement", "Tyres"),
    ("rear dual tyre losing air nail bolt puncture sidewall bulge low tire pressure", "Tyres"),
    ("tyre worn unevenly rim bent wheel alignment lug nuts loose", "Tyres"),
    ("coolant temperature spiked 118C white steam radiator hose burst antifreeze puddle", "Cooling System"),
    ("coolant leak under water pump reservoir dropped radiator fan clutch seized overheating", "Cooling System"),
    ("engine running hot thermostat stuck closed coolant warning alarm", "Cooling System"),
    ("rear-end collision highway crash bumper damage bent frame rail airbag police report", "Accident"),
    ("sideswipe bollard loading bay mirror cracked fender dented accident report filed", "Accident"),
    ("vehicle struck guardrail traffic collision tow truck dispatched", "Accident"),
    ("shipment delayed 4 hours late delivery missed sla window dock congestion bottleneck", "Delivery Delay"),
    ("customer complaint cold-chain cargo arrived late route detour traffic delay eta missed", "Delivery Delay"),
    ("freight dispatch behind schedule warehouse delay", "Delivery Delay"),
    ("electrical short circuit wiring harness tail lights flickering dashboard cluster alternator", "Electrical"),
    ("alternator belt frayed voltage regulator failing charging voltage 12.1V headlights dim", "Electrical"),
    ("fuse blown relay failure wiper motor intermittent inverter fault", "Electrical"),
    ("cab hvac blower fan noisy windshield wiper mirror adjustment routine inspection", "Other"),
    ("seat belt latch sticky cabin door seal worn cargo strap replacement", "Other"),
]

VEHICLE_RE = re.compile(
    r"\b(?:TLX|VH|TRK|FL|UNIT|TRUCK|VAN)(?:-[A-Z]{2,4})?[-\s#]?\d{2,6}\b|\b[A-Z]{2,4}-\d{3,5}\b",
    re.IGNORECASE,
)

LOCATION_PHRASE_RE = re.compile(
    r"\b(?:"
    r"(?:I|US|SR|NH|SH|RT|M)[-\s]?\d{1,4}"
    r"|Highway\s+\d{1,4}"
    r"|Route\s+\d{1,4}"
    r"|Mile(?:post)?\s+\d{1,4}"
    r"|Bengaluru|Bangalore|Chennai|Hyderabad|Mumbai|Pune|Delhi|NCR"
    r"|Electronic City|Peenya|Nelamangala|Sriperumbudur|Ennore|Oragadam"
    r"|Shamshabad|Patancheru|Medchal|Bhiwandi|Panvel|JNPT|Taloja"
    r"|Chakan|Hinjewadi|Pimpri|Okhla|Tughlakabad|Gurgaon|Noida"
    r"|Outer Ring Road|ORR|Mumbai-Pune Expressway|Yamuna Expressway|Eastern Freeway"
    r"|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\s+(?:Hub|Depot|Terminal|Yard|Port|Warehouse|Distribution Center|Station|Plant|Expressway|Bypass|Toll Plaza)"
    r")\b"
)

MEASUREMENT_RE = re.compile(
    r"\b(?:"
    r"-?\d+(?:\.\d+)?\s*(?:°\s*[CF]|deg\s*[CF]|[CF](?=\b)|psi|bar|kpa|v(?:olts?)?|amps?|rpm|mph|km/h|kph|km|miles?|mi|mm|cm|hours?|hrs?|minutes?|mins?|%)"
    r"|P\d{4}"
    r"|SPN\s*\d{2,5}"
    r")\b",
    re.IGNORECASE,
)

STOP_KEYWORDS = {
    "vehicle", "unit", "truck", "driver", "tech", "report", "reported", "experienced",
    "near", "inside", "during", "while", "after", "before", "into", "around", "safe",
    "safely", "found", "observed", "measured", "involved", "involving", "issue", "problem",
    "minor", "major", "sudden", "loud", "heavy", "new", "old", "next", "scheduled",
}


@lru_cache(maxsize=1)
def _get_spacy_nlp():
    """Load lightweight spaCy pipeline, falling back cleanly if model isn't installed."""
    try:
        return spacy.load("en_core_web_sm", disable=["lemmatizer"]) if False else spacy.load("en_core_web_sm")
    except Exception:
        nlp = spacy.blank("en")
        return nlp


@lru_cache(maxsize=1)
def _get_classifier() -> tuple[TfidfVectorizer, LogisticRegression]:
    """Train a lightweight TF-IDF + LogisticRegression classifier on fleet seed phrases."""
    texts = [text for text, _ in TRAINING_SEEDS]
    labels = [label for _, label in TRAINING_SEEDS]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    X = vectorizer.fit_transform(texts)
    clf = LogisticRegression(max_iter=500, C=2.5, random_state=42)
    clf.fit(X, labels)
    return vectorizer, clf


def _dedupe_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        clean = item.strip(" ,.;:")
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            result.append(clean)
    return result


def _extract_vehicle_ids(text: str) -> list[str]:
    matches = [m.group(0).upper().replace("  ", " ") for m in VEHICLE_RE.finditer(text)]
    normalized = []
    for m in matches:
        normalized.append(re.sub(r"^(UNIT|TRUCK|VAN)\s+", r"\1-", m))
    return _dedupe_preserve(normalized)


def _extract_locations(text: str, doc: Any, vehicle_ids: list[str]) -> list[str]:
    locs = [m.group(0) for m in LOCATION_PHRASE_RE.finditer(text)]
    vehicle_keys = {v.lower() for v in vehicle_ids}
    if doc.has_annotation("ENT_IOB"):
        for ent in doc.ents:
            if ent.label_ in {"GPE", "LOC", "FAC"}:
                val = ent.text.strip()
                if (
                    len(val) >= 3
                    and val.lower() not in vehicle_keys
                    and not VEHICLE_RE.fullmatch(val)
                    and not val.isdigit()
                ):
                    locs.append(val)
    return _dedupe_preserve(locs)


def _match_phrases(text_lower: str, phrases: list[str]) -> list[str]:
    matched: list[str] = []
    for phrase in phrases:
        pattern = rf"\b{re.escape(phrase)}\b"
        if re.search(pattern, text_lower):
            if not any(phrase in existing.lower() for existing in matched):
                matched.append(phrase)
    return _dedupe_preserve(matched)


def _extract_measurements(text: str) -> list[str]:
    raw = [m.group(0).strip() for m in MEASUREMENT_RE.finditer(text)]
    return _dedupe_preserve(raw)


def _extract_keywords(
    doc: Any,
    components: list[str],
    symptoms: list[str],
    vehicle_ids: list[str],
) -> list[str]:
    candidates: list[str] = []
    candidates.extend(components[:4])
    candidates.extend(symptoms[:4])
    vehicle_lower = {v.lower() for v in vehicle_ids}

    counts: Counter[str] = Counter()
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space or token.like_num:
            continue
        lemma = (token.lemma_ if token.lemma_ else token.text).lower().strip()
        if (
            len(lemma) < 3
            or lemma in STOP_KEYWORDS
            or lemma in vehicle_lower
            or not re.search(r"[a-z]", lemma)
        ):
            continue
        if token.pos_ in {"NOUN", "PROPN", "ADJ", "VERB", ""}:
            counts[lemma] += 1

    for term, _ in counts.most_common(8):
        if not any(term in existing.lower() for existing in candidates):
            candidates.append(term)
        if len(candidates) >= 8:
            break
    return _dedupe_preserve(candidates)[:8]


def _classify_category(text_lower: str, components: list[str], symptoms: list[str]) -> tuple[str, float]:
    """Blend ML probabilities with domain lexicon evidence for high-accuracy routing."""
    vectorizer, clf = _get_classifier()
    probs = clf.predict_proba(vectorizer.transform([text_lower]))[0]
    ml_scores = dict(zip(clf.classes_, probs))

    lexicon_scores: dict[str, float] = {cat: 0.0 for cat in CATEGORIES}
    combined_context = " ".join([text_lower] + components + symptoms)
    for cat, kws in CATEGORY_KEYWORDS.items():
        for kw in kws:
            if re.search(rf"\b{re.escape(kw)}\b", combined_context):
                weight = 1.6 if " " in kw else 1.0
                lexicon_scores[cat] += weight

    max_lex = max(lexicon_scores.values()) or 1.0
    blended: dict[str, float] = {}
    for cat in CATEGORIES:
        ml_part = ml_scores.get(cat, 0.0)
        lex_part = lexicon_scores[cat] / max_lex if max(lexicon_scores.values()) > 0 else 0.0
        blended[cat] = 0.42 * ml_part + 0.58 * lex_part

    best_cat = max(blended, key=blended.get)
    raw_conf = blended[best_cat]
    if max(lexicon_scores.values()) == 0 and ml_scores.get(best_cat, 0.0) < 0.24:
        best_cat = "Other"
        raw_conf = max(0.45, ml_scores.get("Other", 0.45))

    confidence = round(min(0.99, max(0.42, raw_conf)), 2)
    return best_cat, confidence


def _assign_severity(text_lower: str, category: str, measurements: list[str]) -> str:
    """Assign severity strictly from safety, operational, and quantitative evidence."""
    critical_triggers = [
        "brake failure", "air brake line ruptured", "runaway ramp", "blowout",
        "tread separation", "0 psi", "fire", "flames", "rollover", "airbag",
        "injury", "injured", "tow dispatched", "tow truck", "seized", "immobilize",
        "rear-end collision", "head-on", "bent frame rail", "complete",
    ]
    high_triggers = [
        "overheating", "overheated", "white steam", "coolant leak", "stalled",
        "knocking", "oil pressure warning", "loss of power", "failed to crank",
        "short circuit", "abs warning", "flickering", "losing air", "puncture",
        "black exhaust smoke", "collision", "missed sla", "delayed by",
        "alternator", "voltage regulator", "spongy brake", "grinding noise",
    ]
    medium_triggers = [
        "worn", "corroded", "corrosion", "parasitic draw", "intermittent",
        "sideswipe", "cracked", "dented", "delay", "late", "frayed", "surging",
    ]

    # Quantitative escalation checks
    for m in measurements:
        num_match = re.search(r"(\d+(?:\.\d+)?)", m)
        if not num_match:
            continue
        val = float(num_match.group(1))
        m_low = m.lower()
        if ("c" in m_low or "°c" in m_low) and "cm" not in m_low and val >= 112:
            return "Critical"
        if "psi" in m_low and val <= 50:
            return "Critical"
        if "v" in m_low and val <= 10.6:
            return "Critical"
        if "hour" in m_low and val >= 3.0 and category == "Delivery Delay":
            return "High"

    if any(t in text_lower for t in critical_triggers):
        return "Critical"
    if any(t in text_lower for t in high_triggers):
        return "High"
    if any(t in text_lower for t in medium_triggers):
        return "Medium"
    if category in {"Accident", "Braking"}:
        return "High"
    return "Low"


def _build_summary(
    raw_text: str,
    vehicle_ids: list[str],
    locations: list[str],
    components: list[str],
    symptoms: list[str],
    measurements: list[str],
    category: str,
    severity: str,
) -> str:
    """Create a crisp executive summary grounded in extracted entities."""
    unit_str = ", ".join(vehicle_ids[:2]) if vehicle_ids else "Unassigned vehicle"
    loc_str = f" near {locations[0]}" if locations else ""
    issue_parts = symptoms[:2] or components[:2]
    issue_str = ", ".join(issue_parts) if issue_parts else category.lower() + " anomaly"
    meas_str = f" ({', '.join(measurements[:2])})" if measurements else ""

    summary = f"[{severity}] {unit_str}{loc_str}: {issue_str}{meas_str} — classified under {category}."
    if len(summary) > 210 and raw_text:
        return summary[:207] + "..."
    return summary


def analyze_incident(raw_text: str) -> dict[str, Any]:
    """Run full NLP extraction, classification, severity scoring, and action recommendation."""
    clean_text = " ".join((raw_text or "").strip().split())
    if not clean_text:
        raise ValueError("Incident text cannot be empty.")

    nlp = _get_spacy_nlp()
    doc = nlp(clean_text)
    text_lower = clean_text.lower()

    vehicle_ids = _extract_vehicle_ids(clean_text)
    locations = _extract_locations(clean_text, doc, vehicle_ids)
    components = _match_phrases(text_lower, COMPONENT_PHRASES)
    symptoms = _match_phrases(text_lower, SYMPTOM_PHRASES)
    measurements = _extract_measurements(clean_text)
    keywords = _extract_keywords(doc, components, symptoms, vehicle_ids)

    category, confidence = _classify_category(text_lower, components, symptoms)
    severity = _assign_severity(text_lower, category, measurements)
    summary = _build_summary(
        clean_text,
        vehicle_ids,
        locations,
        components,
        symptoms,
        measurements,
        category,
        severity,
    )
    suggested_action = SUGGESTED_ACTIONS.get(category, SUGGESTED_ACTIONS["Other"]).get(
        severity, SUGGESTED_ACTIONS["Other"]["Medium"]
    )

    return {
        "raw_text": clean_text,
        "vehicle_ids": vehicle_ids,
        "locations": locations,
        "components": components,
        "symptoms": symptoms,
        "measurements": measurements,
        "keywords": keywords,
        "category": category,
        "severity": severity,
        "confidence": confidence,
        "summary": summary,
        "suggested_action": suggested_action,
    }
