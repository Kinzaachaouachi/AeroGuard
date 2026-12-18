from __future__ import annotations

import json
import math
import os
import re
import threading
from copy import deepcopy
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
# Load the project root configuration without replacing explicitly supplied
# process environment values. No configuration values are logged or returned.
load_dotenv(ROOT / ".env", override=False)
ARTIFACTS = ROOT / "assets" / "models" / "objective2"
DATA = ROOT / "data" / "objective2"
METRICS = DATA / "metrics"
SCHEMA_PATH = Path(__file__).resolve().parent / "narrative_extraction_schema.json"
HAZARD_DIR = ARTIFACTS / "hazard_tfidf"

from .narrative_cleaning import clean_narrative
from .hazard_inference import load_hazard_predictor, predict_hazards
from .multimodal import MultimodalPredictor, MultimodalUnavailable, capability_status


def groq_configuration_status() -> dict[str, Any]:
    configured = bool(os.getenv("GROQ_API_KEY", "").strip())
    return {
        "status": "ready" if configured else "unavailable",
        "configured": configured,
        "reason": None if configured else "GROQ_API_KEY is not configured.",
    }


PREPROCESSING_CONSISTENCY = {
    "status": "unresolved",
    "inference": "NFKC normalization, NUL replacement, and whitespace normalization; no outcome masking.",
    "evaluation": "Held-out temporal test artifact contains outcome-masked narratives.",
    "reason": "The exact evaluation masking implementation is not included in the packaged artifacts, so it cannot be reproduced safely for inference.",
}

ENVIRONMENTAL_FIELDS = [
    ("Weather category", "wx_cond_basic"), ("Sky, non-ceiling", "sky_cond_nonceil"),
    ("Non-ceiling height", "sky_nonceil_ht"), ("Sky, ceiling", "sky_cond_ceil"),
    ("Ceiling height", "sky_ceil_ht"), ("Visibility (statute miles)", "vis_sm"),
    ("Wind direction (degrees)", "wind_dir_deg"), ("Wind speed (knots)", "wind_vel_kts"),
    ("Wind gust (knots)", "gust_kts"), ("Temperature", "wx_temp"),
    ("Dew point", "wx_dew_pt"), ("Light conditions", "light_cond"),
    ("Altimeter setting", "altimeter"), ("Airport distance", "apt_dist"),
    ("Airport elevation", "apt_elev"),
]

PROFILE_FIELDS = [
    ("Accident date", "ev_date"), ("NTSB reference", "ntsb_no"), ("Event type", "ev_type"),
    ("City", "ev_city"), ("State", "ev_state"), ("Country", "ev_country"),
    ("Recorded severity", "ev_highest_injury"), ("Local event time", "ev_time"),
    ("Weather category", "wx_cond_basic"), ("Visibility", "vis_sm"),
    ("Wind speed", "wind_vel_kts"), ("Light conditions", "light_cond"),
]


def _records(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


class InvestigationService:
    def __init__(self, data_dir: Path = DATA, artifacts_dir: Path = ARTIFACTS, metrics_dir: Path = METRICS):
        self.extraction_configuration = groq_configuration_status()
        self.data = Path(data_dir)
        self.artifacts = Path(artifacts_dir)
        self.metrics_dir = Path(metrics_dir)
        self.events = _records(self.data / "master_events.csv")
        self.aircraft = _records(self.data / "aircraft_cleaned.csv")
        self.narratives = _records(self.data / "narratives_cleaned.csv")
        self.chronology = _records(self.data / "accident_chronology.csv")
        self.evidence = _records(self.data / "narrative_evidence_sentences.csv")
        self.retrieval = _records(self.data / "hybrid_retrieval_results.csv")
        self._narrative_by_event: dict[str, str] = {}
        for ev_id, group in self.narratives.groupby("ev_id", sort=False):
            pieces = [str(value).strip() for value in group.get("narr_accf", pd.Series(dtype=object)).dropna() if str(value).strip()]
            if pieces:
                self._narrative_by_event[str(ev_id)] = " ".join(pieces)
        self._retrieval_event_by_id = {str(row["ev_id"]): row for row in self.events.to_dict("records")}
        self._retrieval_event_by_casefold_id = {key.casefold(): row for key, row in self._retrieval_event_by_id.items()}
        aircraft_columns = [column for column in ["ev_id", "acft_make", "acft_model", "acft_series", "regis_no", "acft_category"] if column in self.aircraft]
        self._retrieval_aircraft_by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.aircraft[aircraft_columns].to_dict("records"):
            self._retrieval_aircraft_by_event[str(row["ev_id"])].append(row)
        self._live_retrieval_index = None
        self._live_retrieval_index_lock = threading.Lock()
        self.multimodal = MultimodalPredictor(self.data)
        hazard_dir = self.artifacts / "hazard_tfidf"
        self.vectorizer, self.classifier, self.vocabulary = load_hazard_predictor(hazard_dir)
        self._load_severity()
        self.metrics = {
            "validation": json.loads((self.metrics_dir / "hazard_tfidf_validation_metrics.json").read_text(encoding="utf-8")),
            "held_out_masked_test": json.loads((self.metrics_dir / "mode_b_masked_test_metrics.json").read_text(encoding="utf-8")),
        }

    def _load_severity(self):
        d = self.artifacts / "severity"
        self.severity_error = None
        try:
            self.severity_model = joblib.load(d / "balanced_xgboost.joblib")
            self.severity_preprocessor = joblib.load(d / "tabular_preprocessing.joblib")
            self.severity_encoder = joblib.load(d / "categorical_encoder.joblib")
            self.severity_metadata = json.loads((d / "feature_metadata.json").read_text(encoding="utf-8"))
        except Exception as exc:  # dependency issues must not prevent other modes
            self.severity_error = f"Severity artifacts could not be loaded: {type(exc).__name__}: {exc}"
            self.severity_model = self.severity_preprocessor = self.severity_encoder = None
            self.severity_metadata = json.loads((d / "feature_metadata.json").read_text(encoding="utf-8"))

    @staticmethod
    def _clean(row: dict[str, Any]) -> dict[str, Any]:
        result = {}
        for key, value in row.items():
            if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
                result[key] = None
            elif hasattr(value, "item"):
                result[key] = value.item()
            else:
                result[key] = value
        return result

    def search(self, q: str, limit: int = 20):
        q = q.strip()
        if not q:
            return []
        # Search the already loaded master event table and aircraft table. Build a
        # per-event searchable text series once from available columns; pandas
        # handles nulls safely and literal contains avoids treating query text as regex.
        event_columns = [
            "ev_id", "ntsb_no", "ev_type", "ev_city", "ev_state", "ev_country",
            "ev_date", "ev_site_zipcode", "ev_nr_apt_id", "ev_nr_apt_loc",
            "wx_cond_basic", "light_cond", "sky_cond_nonceil", "sky_cond_ceil",
            "metar", "factual_narrative",
        ]
        event_columns = [column for column in event_columns if column in self.events.columns]
        searchable = self.events[event_columns].fillna("").astype(str)
        mask = pd.Series(True, index=self.events.index) if not q else searchable.apply(
            lambda column: column.str.contains(q, case=False, regex=False, na=False)
        ).any(axis=1)

        # Aircraft details are maintained in their own in-memory table. Join their
        # searchable text by event ID so make/model queries find the parent event.
        aircraft_columns = [column for column in ["acft_make", "acft_model", "acft_series", "acft_category"] if column in self.aircraft.columns]
        if "ev_id" in self.aircraft.columns and aircraft_columns:
            aircraft_search = self.aircraft[["ev_id", *aircraft_columns]].copy()
            aircraft_search["_search_text"] = aircraft_search[aircraft_columns].fillna("").astype(str).agg(" ".join, axis=1)
            matching_ids = aircraft_search.loc[
                aircraft_search["_search_text"].str.contains(q, case=False, regex=False, na=False), "ev_id"
            ].astype(str).unique()
            mask |= self.events["ev_id"].astype(str).isin(matching_ids)
        cols = [c for c in ["ev_id", "ntsb_no", "ev_date", "ev_city", "ev_state", "ev_type"] if c in self.events]
        return [self._clean(x) for x in self.events.loc[mask, cols].head(limit).to_dict("records")]

    def search_page(self, q: str = "", limit: int = 12, offset: int = 0, year: str | None = None,
                    aircraft: str | None = None, location: str | None = None, event_type: str | None = None,
                    severity: str | None = None, weather: str | None = None):
        """Return a paged, in-memory accident discovery result set with supported filters."""
        events = self.events
        q = q.strip()
        event_columns = [c for c in ["ev_id", "ntsb_no", "ev_type", "ev_city", "ev_state", "ev_country", "ev_date",
                                      "ev_site_zipcode", "ev_nr_apt_id", "ev_nr_apt_loc", "wx_cond_basic", "light_cond",
                                      "sky_cond_nonceil", "sky_cond_ceil", "metar", "factual_narrative"] if c in events]
        searchable = events[event_columns].fillna("").astype(str)
        mask = pd.Series(True, index=events.index) if not q else searchable.apply(
            lambda col: col.str.contains(q, case=False, regex=False, na=False)
        ).any(axis=1)

        ac = self.aircraft
        ac_fields = [c for c in ["acft_make", "acft_model", "acft_series", "acft_category", "regis_no"] if c in ac]
        aircraft_search = pd.Series("", index=ac.index, dtype="object")
        if "ev_id" in ac.columns and ac_fields:
            aircraft_search = ac[ac_fields].fillna("").astype(str).agg(" ".join, axis=1)
            if q:
                ids = ac.loc[aircraft_search.str.contains(q, case=False, regex=False, na=False), "ev_id"].astype(str).unique()
                mask |= events["ev_id"].astype(str).isin(ids)
            if aircraft and aircraft.strip():
                ids = ac.loc[aircraft_search.str.contains(aircraft.strip(), case=False, regex=False, na=False), "ev_id"].astype(str).unique()
                mask &= events["ev_id"].astype(str).isin(ids)

        def filter_column(column: str, value: str | None):
            nonlocal mask
            if value and value.strip() and column in events.columns:
                mask &= events[column].fillna("").astype(str).str.contains(value.strip(), case=False, regex=False, na=False)

        filter_column("event_year" if "event_year" in events.columns else "ev_year", year)
        filter_column("ev_type", event_type)
        filter_column("ev_highest_injury", severity)
        filter_column("wx_cond_basic", weather)
        if location and location.strip():
            location_columns = [c for c in ["ev_city", "ev_state", "ev_country", "ev_site_zipcode", "ev_nr_apt_loc"] if c in events.columns]
            mask &= events[location_columns].fillna("").astype(str).apply(
                lambda col: col.str.contains(location.strip(), case=False, regex=False, na=False)
            ).any(axis=1)

        matched = events.loc[mask]
        total = len(matched)
        page_events = matched.iloc[offset:offset + limit]
        selected_columns = [c for c in ["ev_id", "ntsb_no", "ev_date", "ev_year", "event_year", "ev_city", "ev_state", "ev_country", "ev_type", "ev_highest_injury", "wx_cond_basic", "vis_sm", "wind_vel_kts", "light_cond"] if c in events.columns]
        aircraft_display = [c for c in ["ev_id", "acft_make", "acft_model", "acft_series", "regis_no", "acft_category"] if c in ac.columns]
        ac_by_event = {}
        if aircraft_display:
            for row in ac[aircraft_display].drop_duplicates("ev_id").to_dict("records"):
                ac_by_event[str(row["ev_id"])] = row
        results = []
        for row in page_events[selected_columns].to_dict("records"):
            cleaned = self._clean(row)
            cleaned["aircraft"] = self._clean(ac_by_event.get(str(row["ev_id"]), {}))
            results.append(cleaned)
        return {"results": results, "total": total, "offset": offset, "limit": limit, "has_more": offset + len(results) < total}

    def search_filters(self):
        events = self.events
        def values(column):
            if column not in events.columns:
                return []
            return sorted(events[column].dropna().astype(str).str.strip().loc[lambda s: s.ne("")].unique().tolist())
        year_column = "event_year" if "event_year" in events.columns else "ev_year"
        return {"years": values(year_column), "event_types": values("ev_type"), "severity": values("ev_highest_injury"), "weather": values("wx_cond_basic")}

    def _hazards(self, text: str, top_k=5):
        return predict_hazards(text, self.vectorizer, self.classifier, self.vocabulary, top_k=top_k).to_dict(orient="records")

    def _evidence_completeness(self, event: dict, aircraft: list[dict], narrative: str,
                               chronology: list[dict], evidence: list[dict]):
        environment = [
            {"label": label, "field": field, "value": event.get(field), "source": "master_events.csv"}
            for label, field in ENVIRONMENTAL_FIELDS
            if event.get(field) is not None and str(event.get(field)).strip()
        ]
        missing = []
        for label, field in PROFILE_FIELDS:
            if event.get(field) is None or not str(event.get(field)).strip():
                missing.append({"field": label, "source": "master_events.csv", "reason": "Not recorded in the supplied event row."})
        aircraft_fields = [("make", "acft_make"), ("model", "acft_model"), ("series", "acft_series"), ("registration", "regis_no"), ("category", "acft_category")]
        if not aircraft:
            missing.append({"field": "Aircraft details", "source": "aircraft_cleaned.csv", "reason": "No aircraft rows are available for this event."})
        for index, item in enumerate(aircraft, start=1):
            aircraft_key = item.get("Aircraft_Key")
            aircraft_label = f"Aircraft {aircraft_key}" if aircraft_key is not None else f"Aircraft row {index}"
            for label, field in aircraft_fields:
                if item.get(field) is None or not str(item.get(field)).strip():
                    missing.append({"field": f"{aircraft_label} {label}", "source": "aircraft_cleaned.csv", "reason": "Not recorded for this aircraft."})
        if not narrative.strip():
            missing.append({"field": "Factual narrative", "source": "narratives_cleaned.csv", "reason": "No factual narrative text is available."})
        if not evidence:
            missing.append({"field": "Narrative sentence excerpts", "source": "narrative_evidence_sentences.csv", "reason": "No sentence-level evidence rows are available."})
        if not chronology:
            missing.append({"field": "Occurrence sequence", "source": "accident_chronology.csv", "reason": "No occurrence sequence rows are available."})

        finding_count = event.get("finding_record_count")
        finding_count = int(float(finding_count)) if finding_count is not None and str(finding_count).strip() else 0
        findings = {
            "status": "count_only" if finding_count else "none_recorded",
            "recorded_count": finding_count,
            "detail_available": False,
            "source": "master_events.csv",
            "reason": "The package records a finding count but does not include the individual NTSB finding statements.",
        }
        missing.append({"field": "Individual NTSB finding statements", "source": "application package", "reason": findings["reason"]})
        sections = {
            "factual_narrative": {"status": "available" if evidence else "unavailable", "source": "narrative_evidence_sentences.csv", "source_fields": sorted({str(item.get("source_field")) for item in evidence if item.get("source_field")}), "sentence_count": len(evidence)},
            "official_findings": findings,
            "environmental_information": {"status": "available" if environment else "unavailable", "source": "master_events.csv", "field_count": len(environment)},
            "occurrence_sequence": {"status": "available" if chronology else "unavailable", "source": "accident_chronology.csv", "record_count": len(chronology), "order_scope": "per_aircraft"},
        }
        return environment, findings, sections, missing

    @staticmethod
    def _retrieval_tokens(text: str) -> list[str]:
        """Tokenization for the separate live lexical method (not the original hybrid system)."""
        return re.findall(r"[a-z0-9]+", str(text).casefold())

    def _ensure_live_retrieval_index(self):
        if self._live_retrieval_index is not None:
            return self._live_retrieval_index
        with self._live_retrieval_index_lock:
            if self._live_retrieval_index is not None:
                return self._live_retrieval_index
            document_ids: list[str] = []
            term_frequencies: list[Counter[str]] = []
            postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
            lengths: list[int] = []
            document_frequency: Counter[str] = Counter()
            for ev_id, text in self._narrative_by_event.items():
                counts = Counter(self._retrieval_tokens(text))
                if not counts:
                    continue
                index = len(document_ids)
                document_ids.append(ev_id)
                term_frequencies.append(counts)
                lengths.append(sum(counts.values()))
                for term, frequency in counts.items():
                    postings[term].append((index, frequency))
                    document_frequency[term] += 1
            self._live_retrieval_index = {
                "document_ids": document_ids,
                "term_frequencies": term_frequencies,
                "postings": postings,
                "lengths": lengths,
                "document_frequency": document_frequency,
                "average_length": sum(lengths) / len(lengths) if lengths else 0.0,
            }
        return self._live_retrieval_index

    def _live_lexical_matches(self, query_text: str, query_ev_id: str, limit: int):
        index = self._ensure_live_retrieval_index()
        query_terms = set(self._retrieval_tokens(query_text))
        if not query_terms or not index["document_ids"] or not index["average_length"]:
            return []
        document_count = len(index["document_ids"])
        average_length = index["average_length"]
        k1, b = 1.5, 0.75
        scores: dict[int, float] = defaultdict(float)
        contributions: dict[int, dict[str, float]] = defaultdict(dict)
        for term in query_terms:
            matching = index["postings"].get(term, ())
            if not matching:
                continue
            df = index["document_frequency"][term]
            inverse_document_frequency = math.log(1.0 + (document_count - df + 0.5) / (df + 0.5))
            for document_index, frequency in matching:
                candidate_id = index["document_ids"][document_index]
                if candidate_id.casefold() == query_ev_id.casefold():
                    continue
                length = index["lengths"][document_index]
                contribution = inverse_document_frequency * (frequency * (k1 + 1.0)) / (frequency + k1 * (1.0 - b + b * length / average_length))
                scores[document_index] += contribution
                contributions[document_index][term] = contribution
        ranked = sorted(scores, key=lambda doc_index: (-scores[doc_index], index["document_ids"][doc_index]))[:limit]
        matches = []
        for rank, doc_index in enumerate(ranked, start=1):
            ev_id = index["document_ids"][doc_index]
            event = self._retrieval_event_by_id.get(ev_id)
            if event is None:
                continue
            shared_terms = sorted(contributions[doc_index], key=lambda term: (-contributions[doc_index][term], term))[:5]
            matches.append({
                "rank": rank,
                "bm25_score": float(scores[doc_index]),
                "similarity_method": "live_narrative_bm25",
                "similarity_reason": "Shared factual-narrative terms: " + ", ".join(shared_terms),
                "shared_terms": shared_terms,
                "event": self._clean(event),
                "aircraft": [self._clean(row) for row in self._retrieval_aircraft_by_event.get(ev_id, [])],
            })
        return matches

    def similar_cases_for(self, ev_id: str, limit: int = 5) -> dict[str, Any]:
        requested_id = str(ev_id).strip()
        event = self._retrieval_event_by_casefold_id.get(requested_id.casefold())
        if event is None:
            return {"status": "not_found", "source": None, "reason": "Event ID was not found in the supplied historical dataset.", "results": []}
        canonical_id = str(event["ev_id"])

        # Validation-time hybrid rankings are returned as-is and are never mixed
        # with the explicitly separate live lexical method.
        related = self.retrieval[self.retrieval.query_ev_id.astype(str).str.casefold() == canonical_id.casefold()].sort_values("rank", kind="stable")
        if not related.empty:
            results = []
            seen: set[str] = set()
            for item in related.to_dict("records"):
                candidate_id = str(item["retrieved_ev_id"])
                folded_id = candidate_id.casefold()
                if folded_id == canonical_id.casefold() or folded_id in seen:
                    continue
                seen.add(folded_id)
                candidate = self._retrieval_event_by_id.get(candidate_id)
                results.append({
                    "rank": int(item["rank"]),
                    "rrf_score": float(item["rrf_score"]),
                    "similarity_method": "precomputed_hybrid_validation",
                    "similarity_reason": None,
                    "event": self._clean(candidate) if candidate is not None else {"ev_id": candidate_id},
                    "aircraft": [self._clean(row) for row in self._retrieval_aircraft_by_event.get(candidate_id, [])],
                })
                if len(results) >= limit:
                    break
            if results:
                return {"status": "available", "source": "precomputed_validation", "reason": None, "explanation_note": "The saved validation results contain ranks and a combined score, but no per-case explanation.", "results": results}
            return {"status": "unavailable", "source": "precomputed_validation", "reason": "The saved validation result set contains no usable candidates after self-match and duplicate exclusion.", "results": []}

        narrative = self._narrative_by_event.get(canonical_id, "")
        if not narrative.strip():
            return {"status": "unavailable", "source": None, "reason": "No factual narrative is available to form a live lexical retrieval query.", "results": []}
        results = self._live_lexical_matches(narrative, canonical_id, limit)
        if not results:
            return {"status": "unavailable", "source": "live_narrative_bm25", "reason": "No other historical narrative shares searchable terms with this event.", "results": []}
        return {"status": "available", "source": "live_narrative_bm25", "reason": None, "explanation_note": "Live results use lexical overlap across the packaged factual narratives. No semantic embedding, structured similarity, or original temporal/split restriction is applied.", "results": results}

    def _severity(self, event: dict, aircraft: pd.DataFrame):
        if self.severity_model is None:
            return {"available": False, "status": "unavailable", "reason": self.severity_error}
        # The package metadata gives transformed dimensions, while raw feature names
        # are intentionally generic. Avoid guessing a training feature mapping.
        needed = self.severity_metadata.get("numerical_features", []) + self.severity_metadata.get("categorical_features", [])
        return {"available": False, "status": "unavailable", "reason": "S1 raw feature mapping is not supplied; severity inference is withheld rather than inferred from potentially mismatched event columns.", "required_feature_count": len(needed)}

    def historical(self, ev_id: str, hazard_method: str = "tfidf"):
        match = self.events[self.events.ev_id.astype(str).str.casefold() == ev_id.strip().casefold()]
        if match.empty:
            return None
        event = self._clean(match.iloc[0].to_dict())
        aircraft_df = self.aircraft[self.aircraft.ev_id.astype(str) == str(event["ev_id"])]
        aircraft = [self._clean(x) for x in aircraft_df.to_dict("records")]
        narrative_df = self.narratives[self.narratives.ev_id.astype(str) == str(event["ev_id"])]
        if hazard_method == "multimodal":
            narrative_values = narrative_df.get("narr_accf", pd.Series(dtype=str)).fillna("").astype(str).str.strip()
            narrative = " ".join(narrative_values[narrative_values.ne("")].drop_duplicates().tolist())
            multimodal_result = self.multimodal.predict_event(str(event["ev_id"]), narrative)
            hazards = multimodal_result["hazard_predictions"]
        elif hazard_method == "tfidf":
            narrative = " ".join(str(s) for s in narrative_df.get("narr_accf", pd.Series(dtype=str)).dropna() if str(s).strip())
            hazards = self._hazards(narrative) if narrative else []
            multimodal_result = None
        else:
            raise ValueError("Unsupported hazard analysis method.")
        for rank, prediction in enumerate(hazards, start=1):
            prediction["rank"] = rank
            prediction["evidence_attribution"] = {
                "status": "unavailable",
                "sentence_references": [],
                "reason": "The supplied data does not link hazard categories to individual narrative sentences.",
            }
        chron = self.chronology[self.chronology.ev_id.astype(str) == str(event["ev_id"])].sort_values(["Aircraft_Key", "Occurrence_No"], kind="stable")
        evid = self.evidence[self.evidence.ev_id.astype(str) == str(event["ev_id"])].sort_values(["Aircraft_Key", "sentence_no"], kind="stable")
        chronology = [self._clean(x) for x in chron.to_dict("records")]
        evidence = [self._clean(x) for x in evid.to_dict("records")]
        environmental, official_findings, evidence_sections, missing_information = self._evidence_completeness(
            event, aircraft, narrative, chronology, evidence
        )
        retrieval = self.similar_cases_for(str(event["ev_id"]), limit=5)
        return {
            "event": event,
            "aircraft": aircraft,
            "narrative": narrative,
            "hazard_predictions": hazards,
            "hazard_method": "multimodal_nb04" if multimodal_result else "tfidf",
            "multimodal_analysis": multimodal_result,
            "modality_availability": {
                "narrative": {"status": "available" if narrative.strip() else "missing", "source": "narratives_cleaned.csv · narr_accf"},
                "structured": {"status": "available" if aircraft else "partial", "source": "master_events.csv + aircraft_cleaned.csv", "aircraft_rows": len(aircraft)},
                "occurrence_sequence": {"status": "available" if chronology else "missing", "source": "accident_chronology.csv", "record_count": len(chronology)},
            },
            "hazard_status": "model_prediction_not_confirmed_finding",
            "severity": self._severity(event, aircraft_df),
            "chronology": chronology,
            "evidence": evidence,
            "environmental_information": environmental,
            "official_findings": official_findings,
            "evidence_sections": evidence_sections,
            "missing_information": missing_information,
            "similar_cases": retrieval["results"],
            "similar_cases_available": retrieval["status"] == "available",
            "similar_cases_status": retrieval["status"],
            "similar_cases_source": retrieval["source"],
            "similar_cases_reason": retrieval["reason"],
            "similar_cases_explanation_note": retrieval.get("explanation_note"),
            "limitations": ["Hazard scores are uncalibrated model estimates, not confirmed causes.", "Severity is a structured S1 estimate and is unavailable when validated raw feature mapping or dependencies are missing.", "Precomputed hybrid retrieval is available for 1,271 validation queries; other events use separate live narrative BM25 lexical retrieval when a factual narrative is available. This live method does not reproduce the missing semantic or structured retrieval components.", "This research prototype does not establish official NTSB conclusions."],
        }

    def new_narrative(self, text: str, hazard_method: str = "tfidf"):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Narrative text must not be empty.")
        if len(text) > 100000:
            raise ValueError("Narrative text exceeds the 100,000 character limit.")
        if hazard_method == "multimodal":
            raise MultimodalUnavailable("Three-modality analysis requires a historical event record with structured accident fields and its occurrence sequence. Narrative-only submissions cannot supply those inputs.")
        if hazard_method != "tfidf":
            raise ValueError("Unsupported hazard analysis method.")
        cleaned = clean_narrative(text)
        hazards = self._hazards(cleaned)
        extraction = None
        configuration = groq_configuration_status()
        status = "unavailable"
        message = configuration["reason"]
        if configuration["configured"]:
            try:
                from .groq_extraction import extract_structured_fields
                extraction = extract_structured_fields(cleaned, SCHEMA_PATH)
                status = extraction.get("status", "failed")
                message = extraction.get("message") or ("Structured extraction did not produce usable validated fields." if status == "failed" else None)
            except Exception:
                # Provider details may contain request data or credentials.
                extraction = {"status": "failed", "errors": ["Structured extraction failed. Check provider availability and server configuration."], "validation": {"valid": False, "partial": False, "errors": ["Structured extraction failed."]}, "fields": {}}
                status = "failed"
                message = "Structured extraction failed. Check provider availability and server configuration."
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        fields = (extraction or {}).get("fields", {})
        return {
            "mode": "new_narrative", "submitted_narrative": text, "cleaned_narrative": cleaned,
            "hazard_predictions": hazards,
            "hazard_method": "tfidf",
            "multimodal_analysis": None,
            "extraction_status": status,
            "extraction_message": message,
            "structured_extraction": extraction,
            "extraction_errors": (extraction or {}).get("errors", (extraction or {}).get("validation", {}).get("errors", [])),
            "preprocessing_consistency": PREPROCESSING_CONSISTENCY,
            "field_status": {name: fields.get(name, {"status": "missing", "value": None, "evidence": None}) for name in schema["fields"]},
            "severity": {"available": False, "status": "unavailable", "reason": "No validated narrative-only severity model is available."},
            "limitations": ["Hazard probabilities are not calibrated.", "Extracted values require investigator review and are not causal findings.", "Outcome masking in the held-out evaluation does not eliminate all indirect outcome clues."],
        }

    def report(self, mode: str, payload: dict, snapshot: dict | None = None):
        """Format a report only from an investigation response already reviewed by the user."""
        if snapshot is None:
            raise ValueError("A reviewed investigation snapshot is required to create a report. Run the investigation first and submit its response as snapshot.")
        if mode == "historical":
            event = snapshot.get("event")
            if not isinstance(event, dict) or not event.get("ev_id"):
                raise ValueError("The historical investigation snapshot is missing its event record.")
            requested_id = payload.get("ev_id")
            if requested_id and str(event["ev_id"]).casefold() != str(requested_id).casefold():
                raise ValueError("The snapshot event ID does not match the requested event ID.")
        elif mode == "new_narrative":
            if snapshot.get("mode") != "new_narrative" or "cleaned_narrative" not in snapshot:
                raise ValueError("The narrative investigation snapshot is missing its reviewed narrative analysis.")
        else:
            raise ValueError("Unsupported investigation report mode.")
        result = deepcopy(snapshot)
        return {
            "title": "AERO Investigation Support Report",
            "mode": mode,
            "investigation_snapshot": result,
            "categories": {
                "observed_facts": result.get("event") or {"narrative": result.get("cleaned_narrative")},
                "model_predictions": {"hazards": result.get("hazard_predictions", []), "severity": result.get("severity")},
                "ai_generated_interpretation": "No additional causal interpretation generated. Review the supplied evidence and predictions independently.",
                "chronology": result.get("chronology", []),
                "evidence": result.get("evidence", []),
                "environmental_information": result.get("environmental_information", []),
                "official_findings": result.get("official_findings", {}),
                "evidence_sections": result.get("evidence_sections", {}),
                "record_missing_information": result.get("missing_information", []),
                "similar_cases": result.get("similar_cases", []),
                "similar_cases_status": result.get("similar_cases_status"),
                "similar_cases_source": result.get("similar_cases_source"),
                "similar_cases_reason": result.get("similar_cases_reason"),
                "similar_cases_explanation_note": result.get("similar_cases_explanation_note"),
                "missing_information": result.get("field_status", {}),
                "limitations": result.get("limitations", []),
                "final_summary": "Hazard outputs are model estimates, not confirmed causes. This report supports investigation and does not replace official findings.",
            },
        }
