"""Query understanding: domain, concepts, acronyms, constraints and intent."""
from __future__ import annotations

import re

from ..ingestion.metadata import DOMAIN_KEYWORDS
from ..schemas.retrieval import NumericConstraint, QueryAnalysis
from ..text_utils import STOPWORDS, tokenize

ACRONYMS: dict[str, str] = {
    "cfd": "computational fluid dynamics",
    "rans": "reynolds-averaged navier-stokes",
    "les": "large eddy simulation",
    "des": "detached eddy simulation",
    "dns": "direct numerical simulation",
    "mdo": "multidisciplinary design optimization",
    "mdao": "multidisciplinary design optimization",
    "mdf": "multidisciplinary feasible",
    "idf": "individual discipline feasible",
    "fem": "finite element method",
    "fea": "finite element analysis",
    "fsi": "fluid-structure interaction",
    "aoa": "angle of attack",
    "le": "leading edge",
    "te": "trailing edge",
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "nn": "neural network",
    "cnn": "convolutional neural network",
    "gan": "generative adversarial network",
    "pod": "proper orthogonal decomposition",
    "dmd": "dynamic mode decomposition",
    "piv": "particle image velocimetry",
    "uav": "unmanned aerial vehicle",
    "he": "hybrid-electric",
    "sfc": "specific fuel consumption",
    "rom": "reduced order model",
    "rbf": "radial basis function",
}

_QUESTION_WORDS = {
    "what", "which", "how", "why", "when", "where", "who", "compare", "find",
    "explain", "describe", "list", "give", "show", "does", "do", "is", "are",
}

_INTENT_PATTERNS: list[tuple[str, str, str]] = [
    (r"\bcompare\b|\bcomparison\b|\bversus\b|\bvs\.?\b|\bdifference", "comparison", "comparison"),
    (r"\bequation\b|\bformula\b|\bderive\b|\bexpression\b", "equation", "equation"),
    (r"\bhow (?:does|do|is|are|can)\b|\bmethod(?:ology)?\b|\bapproach\b|\bprocedure\b|\btechnique\b", "methodology", "methodology"),
    (r"\bnumerical\b|\bvalue\b|\bcoefficient\b|\bpercentage\b|\bhow much\b|\bhow many\b|\bwhat (?:is|was) the (?:drag|lift|mach|reynolds)", "numerical", "numerical result"),
    (r"\brecommend|\bbest practice|\bshould (?:i|we)\b|\bdesign (?:guide|recommendation)", "recommendation", "design recommendation"),
    (r"\blimitation|\buncertaint|\bdrawback|\bchallenge", "limitations", "explanation"),
    (r"\bfind\b|\bstudies\b|\bliterature\b|\bpapers\b|\bresearch\b|\bsurvey\b", "literature", "lookup"),
    (r"\bwhy\b|\bexplain\b|\bmechanism\b|\bhow does\b", "explanation", "explanation"),
]

_MACH_RE = re.compile(
    r"\b(?:mach|m)\s*(?:number)?\s*[=≈~:]?\s*(0?\.\d+|[1-5](?:\.\d+)?)\b", re.IGNORECASE
)
_REYNOLDS_RE = re.compile(
    r"\b(?:re|reynolds)\s*(?:number)?\s*(?:of|=|≈|~|:)?\s*"
    r"([0-9]{1,3}(?:\.[0-9]+)?)\s*(?:[x×]\s*10\s*\^?\s*\{?\s*(-?\d+)\s*\}?|[eE]([+-]?\d+))?",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(19[4-9]\d|20[0-3]\d)\b")
_ANGLE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:deg|degrees|°)\b", re.IGNORECASE)
_RANGE_RE = re.compile(
    r"\b(?:between|from)\s+(\d+(?:\.\d+)?)\s+(?:and|to)\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE
)
_COMPARATOR_RE = re.compile(
    r"\b(?:greater than|more than|above|over|at least|>=|>)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_COMPARATOR_LOW_RE = re.compile(
    r"\b(?:less than|fewer than|below|under|at most|<=|<)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _detect_domains(text: str) -> list[str]:
    lowered = text.lower()
    scores: dict[str, int] = {}
    for domain, words in DOMAIN_KEYWORDS.items():
        score = sum(lowered.count(word) for word in words)
        if score:
            scores[domain] = score
    if not scores:
        return []
    best = max(scores.values())
    # Return all domains within 70% of the best score, strongest first.
    return [d for d, s in sorted(scores.items(), key=lambda kv: -kv[1]) if s >= max(1, best * 0.7)]


def _detect_acronyms(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    lowered = text.lower()
    tokens = set(tokenize(text, remove_stopwords=False))
    for acronym, expansion in ACRONYMS.items():
        if acronym in tokens or re.search(rf"\b{re.escape(acronym.upper())}\b", text):
            found[acronym.upper()] = expansion
    for acronym, expansion in ACRONYMS.items():
        if " " in expansion and expansion in lowered:
            found.setdefault(acronym.upper(), expansion)
    return found


def _detect_intent(text: str) -> tuple[str, str]:
    lowered = text.lower()
    for pattern, intent, answer_type in _INTENT_PATTERNS:
        if re.search(pattern, lowered):
            return intent, answer_type
    if "?" in text and any(w in lowered for w in ("what", "how", "why", "which")):
        return "explanation", "explanation"
    return "general", "explanation"


def _numeric_constraints(text: str) -> list[NumericConstraint]:
    constraints: list[NumericConstraint] = []
    for match in _MACH_RE.finditer(text):
        value = float(match.group(1))
        if 0.0 <= value <= 5.0:
            constraints.append(
                NumericConstraint(kind="mach", operator="==", value=value, raw=match.group(0))
            )
    for match in _REYNOLDS_RE.finditer(text):
        mantissa = float(match.group(1))
        exponent = match.group(2) or match.group(3)
        value = mantissa * (10 ** int(exponent)) if exponent is not None else mantissa
        if value >= 1e2:
            constraints.append(
                NumericConstraint(kind="reynolds", operator="==", value=value, raw=match.group(0))
            )
    for match in _YEAR_RE.finditer(text):
        constraints.append(
            NumericConstraint(kind="year", operator="==", value=float(match.group(1)), raw=match.group(0))
        )
    for match in _ANGLE_RE.finditer(text):
        constraints.append(
            NumericConstraint(kind="angle", operator="==", value=float(match.group(1)), raw=match.group(0))
        )
    for match in _RANGE_RE.finditer(text):
        constraints.append(
            NumericConstraint(
                kind="range",
                operator="between",
                value=float(match.group(1)),
                value_high=float(match.group(2)),
                raw=match.group(0),
            )
        )
    for match in _COMPARATOR_RE.finditer(text):
        constraints.append(
            NumericConstraint(kind="general", operator=">=", value=float(match.group(1)), raw=match.group(0))
        )
    for match in _COMPARATOR_LOW_RE.finditer(text):
        constraints.append(
            NumericConstraint(kind="general", operator="<=", value=float(match.group(1)), raw=match.group(0))
        )
    return constraints


def _concepts(text: str) -> list[str]:
    concepts: list[str] = []
    for token in tokenize(text):
        if token in _QUESTION_WORDS or token in STOPWORDS:
            continue
        if token not in concepts:
            concepts.append(token)
    return concepts[:24]


def _suggest_filters(domains: list[str], text: str, constraints: list[NumericConstraint]) -> dict:
    suggested: dict = {}
    if domains:
        suggested["domain"] = domains[:2]
    lowered = text.lower()
    for regime in ("transonic", "supersonic", "hypersonic", "subsonic", "laminar", "turbulent", "low-reynolds"):
        if regime in lowered:
            suggested["flow_regime"] = [regime]
            break
    if re.search(r"\bnaca\s*[- ]?\d{4,5}\b|\bairfoil\b|\bwing\b|\brotor\b", lowered):
        suggested["geometry"] = ["airfoil"] if ("airfoil" in lowered or "naca" in lowered) else ["wing"]
    if re.search(r"\breview\b|\bsurvey\b", lowered):
        suggested["doc_type"] = ["review"]
    years = [c for c in constraints if c.kind == "year"]
    if years:
        suggested["year_min"] = int(min(c.value for c in years))
    since = re.search(r"\b(?:since|after|from)\s+(19[4-9]\d|20[0-3]\d)", lowered)
    if since:
        suggested["year_min"] = int(since.group(1))
    return suggested


class QueryAnalyzer:
    def analyze(self, query: str) -> QueryAnalysis:
        cleaned = query.strip()
        domains = _detect_domains(cleaned)
        intent, answer_type = _detect_intent(cleaned)
        constraints = _numeric_constraints(cleaned)
        acronyms = _detect_acronyms(cleaned)
        concepts = _concepts(cleaned)
        notes: list[str] = []
        if not domains:
            notes.append("no engineering domain detected from query terms")
        if not concepts:
            notes.append("no technical concepts extracted")
        return QueryAnalysis(
            original_query=cleaned,
            domains=domains,
            concepts=concepts,
            acronyms=acronyms,
            numeric_constraints=constraints,
            intent=intent,
            answer_type=answer_type,
            suggested_filters=_suggest_filters(domains, cleaned, constraints),
            notes=notes,
        )
