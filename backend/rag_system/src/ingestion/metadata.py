"""Best-effort engineering metadata extraction.

Only values that can be *observed* in the filename or text are returned. Fields
are left as ``None`` when nothing is detected — metadata is never fabricated.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..text_utils import STOPWORDS, normalize_whitespace, tokenize
from .pdf_extractor import ExtractedDocument, guess_title

_HEX_SUFFIX = re.compile(r"^[0-9a-f]{6,12}$", re.IGNORECASE)
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")

DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "aerodynamics_cfd": (
        "aerodynamic", "cfd", "computational fluid", "navier-stokes", "turbulence",
        "boundary layer", "drag", "lift", "wake", "flow", "reynolds", "mach",
        "turbulent", "laminar", "separation", "transition", "vortex",
        "aeroacoustic", "ducted", "wind turbine", "prandtl", "richardson",
        "wall-normal", "angular momentum", "injection", "stall", "timescales",
        "dynamic stall", "spalart", "allmaras", "low-mach", "multidimensional",
        "steady flow", "multirotor", "uav", "piv",
    ),
    "airfoil_wing_design": (
        "airfoil", "wing", "naca", "camber", "leading edge", "trailing edge",
        "aspect ratio", "lifting line", "winglet", "flap", "slat", "high-lift",
        "propeller", "rotor", "blade", "variable pitch", "micro slat", "gurney",
        "dragonfly", "lifting wing", "corrugat",
    ),
    "structural_mechanics_topology": (
        "structural", "topology optimization", "stress", "strain", "composite",
        "finite element", "fem", "buckling", "stiffness", "fatigue", "laminate",
        "hydrostatic pressure", "antisymmetrical", "divergence", "modes",
        "elasticity", "basic elasticity", "aircraft structures",
    ),
    "aeroelasticity_flutter": (
        "aeroelastic", "flutter", "divergence", "gust", "vibration", "modal",
        "dynamic response", "unsteady aerodynamic", "limit cycle",
    ),
    "mdao": (
        "multidisciplinary design optimization", "mdao", "mdo", "mdf", "idf",
        "optimization framework", "design optimization", "surrogate",
    ),
    "ai_ml_engineering": (
        "neural network", "machine learning", "deep learning", "cnn", "gan",
        "neural operator", "physics-informed", "surrogate model", "data-driven",
        "neuralfoil", "diffusion", "generative", "adversarial", "airfoil gan",
        "convolutional", "feedforward", "surrogate", "knowledge-based",
    ),
    "certification_airworthiness": (
        "certification", "airworthiness", "far 25", "easa", "cs-25", "safety",
        "requirement", "compliance",
    ),
    "hybrid_electric": (
        "hybrid-electric", "hybrid electric", "electric aircraft", "battery",
        "propulsion", "powertrain", "energy storage",
    ),
}

METHODOLOGY_PATTERNS: list[tuple[str, str]] = [
    (r"\bdirect numerical simulation\b|\bdns\b", "DNS"),
    (r"\blarge eddy simulation\b|\bles\b", "LES"),
    (r"\bdetached eddy simulation\b|\bdes\b", "DES"),
    (r"\b(?:u?r?ans)\b|reynolds-averaged", "RANS"),
    (r"\bwind tunnel\b|\bwind-tunnel\b", "wind tunnel experiment"),
    (r"\bwater tunnel\b", "water tunnel experiment"),
    (r"\bfinite element\b|\bfem\b|\bfea\b", "finite element analysis"),
    (r"\btopology optimization\b", "topology optimization"),
    (r"\bshape optimization\b|\badjoint\b", "shape optimization"),
    (r"\bgenetic algorithm\b", "genetic algorithm"),
    (r"\bneural network\b|\bcnn\b|\bgan\b|\bdeep learning\b", "machine learning"),
    (r"\bneural operator\b", "neural operator"),
    (r"\bparticle image velocimetry\b|\bpiv\b", "PIV"),
    (r"\bpanel method\b", "panel method"),
    (r"\blattice boltzmann\b|\blbm\b", "lattice Boltzmann"),
    (r"\bproper orthogonal decomposition\b|\bpod\b", "POD"),
]

SOLVER_PATTERNS: list[tuple[str, str]] = [
    (r"\bopenfoam\b", "OpenFOAM"),
    (r"\bsu2\b", "SU2"),
    (r"\bfluent\b", "Ansys Fluent"),
    (r"\bansys\b", "Ansys"),
    (r"\bstar[- ]ccm\b", "STAR-CCM+"),
    (r"\bcfd\+\+\b", "CFD++"),
    (r"\bxfoil\b", "XFOIL"),
    (r"\boverflow\b", "OVERFLOW"),
    (r"\bnastran\b", "NASTRAN"),
    (r"\babaqus\b", "Abaqus"),
]

GEOMETRY_PATTERNS: list[tuple[str, str]] = [
    (r"\bnaca\s*[- ]?\d{4,5}\b", "NACA airfoil"),
    (r"\bairfoil\b", "airfoil"),
    (r"\bwing\b", "wing"),
    (r"\brotor\b|\bpropeller\b", "rotor"),
    (r"\bblade\b", "blade"),
    (r"\bcylinder\b", "cylinder"),
    (r"\bcavity\b", "cavity"),
    (r"\bduct\b|\bdiffuser\b|\bnozzle\b", "duct"),
    (r"\bcorrugat", "corrugated surface"),
    (r"\bfuselage\b", "fuselage"),
]

FLOW_REGIMES: list[tuple[str, str]] = [
    (r"\btransonic\b", "transonic"),
    (r"\bsupersonic\b", "supersonic"),
    (r"\bhypersonic\b", "hypersonic"),
    (r"\bsubsonic\b", "subsonic"),
    (r"\blow[- ]reynolds\b", "low-Reynolds"),
    (r"\bhigh[- ]reynolds\b", "high-Reynolds"),
    (r"\bturbulent\b", "turbulent"),
    (r"\blaminar\b", "laminar"),
    (r"\bunsteady\b", "unsteady"),
    (r"\bsteady\b", "steady"),
    (r"\bdynamic stall\b", "dynamic stall"),
]

DOC_TYPES: list[tuple[str, str]] = [
    (r"\breview\b|\bsurvey\b", "review"),
    (r"\bexperiment", "experimental study"),
    (r"\bnumerical\b|\bsimulation\b|\bcomputational\b", "numerical study"),
    (r"\btheoretical\b|\banalytical\b", "theoretical study"),
    (r"\bthesis\b|\bdissertation\b", "thesis"),
    (r"\bworkshop\b|\bconference\b|\bproceedings\b", "conference paper"),
]

_REYNOLDS_RE = re.compile(
    r"\bRe\s*(?:number\s*)?[=≈~:]?\s*([0-9]{1,3}(?:\.[0-9]+)?)\s*"
    r"(?:[x×]\s*10\s*\^?\s*\{?\s*(-?\d+)\s*\}?|[eE]([+-]?\d+))?",
    re.IGNORECASE,
)
_MACH_RE = re.compile(
    r"\bM(?:ach)?\s*(?:number\s*)?[=≈~:]?\s*((?:0\.\d+)|(?:[1-5]\.\d+|[1-5]))\b"
)


@dataclass
class DocumentMetadata:
    title: str | None = None
    authors: list[str] | None = None
    year: int | None = None
    doc_type: str | None = None
    domain: str | None = None
    subdomain: str | None = None
    methodology: str | None = None
    geometry: str | None = None
    flow_regime: str | None = None
    solver: str | None = None
    validation_type: str | None = None
    reynolds_min: float | None = None
    reynolds_max: float | None = None
    mach_min: float | None = None
    mach_max: float | None = None
    keywords: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_filename(stem: str) -> tuple[int | None, str | None, str | None]:
    parts = [p for p in stem.split("_") if p]
    year: int | None = None
    author: str | None = None
    if parts and re.fullmatch(r"\d{4}", parts[0]):
        candidate = int(parts[0])
        if 1900 <= candidate <= 2100:
            year = candidate
    if len(parts) >= 2:
        name = parts[1]
        if name.lower() not in {"unknown", "unk", "na"}:
            author = name.replace("-", " ").title()
    title_parts = [p for p in parts[2:] if not _HEX_SUFFIX.match(p)]
    title = " ".join(title_parts).strip() or None
    if title:
        title = re.sub(r"\s+", " ", title)
    return year, author, title


def _score_domains(text: str) -> tuple[str | None, str | None]:
    lowered = text.lower()
    scores: dict[str, int] = {}
    for domain, words in DOMAIN_KEYWORDS.items():
        scores[domain] = sum(lowered.count(w) for w in words)
    best_domain = max(scores, key=scores.get) if scores else None
    if best_domain and scores[best_domain] == 0:
        return None, None
    # A very rough subdomain: strongest keyword within the winning domain.
    subdomain = None
    if best_domain:
        candidates = sorted(
            ((lowered.count(w), w) for w in DOMAIN_KEYWORDS[best_domain]), reverse=True
        )
        if candidates and candidates[0][0] > 0:
            subdomain = candidates[0][1]
    return best_domain, subdomain


def _first_match(text: str, patterns: list[tuple[str, str]]) -> str | None:
    for pattern, label in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return label
    return None


def _extract_numbers(text: str) -> tuple[float | None, float | None, float | None, float | None]:
    reynolds: list[float] = []
    for match in _REYNOLDS_RE.finditer(text):
        mantissa = float(match.group(1))
        exponent = match.group(2) or match.group(3)
        if exponent is not None:
            value = mantissa * (10 ** int(exponent))
        else:
            value = mantissa
        if 1e2 <= value <= 1e9:
            reynolds.append(value)
    machs: list[float] = []
    for match in _MACH_RE.finditer(text):
        value = float(match.group(1))
        if 0.0 <= value <= 5.0:
            machs.append(value)
    re_min = min(reynolds) if reynolds else None
    re_max = max(reynolds) if reynolds else None
    m_min = min(machs) if machs else None
    m_max = max(machs) if machs else None
    return re_min, re_max, m_min, m_max


def _extract_keywords(text: str, limit: int = 15) -> list[str]:
    counts = Counter(tokenize(text))
    top = [token for token, _ in counts.most_common(limit)]
    acronyms = [a for a in dict.fromkeys(_ACRONYM.findall(text)) if a.lower() not in STOPWORDS]
    combined: list[str] = []
    for token in acronyms + top:
        low = token.lower()
        if low not in {c.lower() for c in combined}:
            combined.append(token)
    return combined[:limit]


def extract_metadata(doc: ExtractedDocument, filename: str | None = None) -> DocumentMetadata:
    path = doc.path
    filename = filename or path.name
    stem = Path(filename).stem
    year, author, filename_title = _parse_filename(stem)
    text = doc.full_text
    lowered = text.lower()

    title = guess_title(doc) or filename_title
    if title and len(title) < 4:
        title = filename_title or title

    domain, subdomain = _score_domains(text)
    methodology = _first_match(text, METHODOLOGY_PATTERNS)
    solver = _first_match(text, SOLVER_PATTERNS)
    geometry = _first_match(text, GEOMETRY_PATTERNS)
    flow_regime = _first_match(text, FLOW_REGIMES)
    doc_type = _first_match(text, DOC_TYPES)
    re_min, re_max, m_min, m_max = _extract_numbers(text)

    validation_type = None
    if re.search(r"\b(?:validat|compar).{0,40}experiment", lowered) or re.search(
        r"\bwind tunnel\b", lowered
    ):
        validation_type = "experimental validation"
    elif re.search(r"\bvalidat", lowered):
        validation_type = "numerical validation"
    elif re.search(r"\bbenchmark\b", lowered):
        validation_type = "benchmark"

    extra: dict = {}
    if doc.pdf_author and not author:
        author = doc.pdf_author
    if doc.needs_ocr:
        extra["needs_ocr"] = True

    return DocumentMetadata(
        title=title,
        authors=[author] if author else None,
        year=year,
        doc_type=doc_type,
        domain=domain,
        subdomain=subdomain,
        methodology=methodology,
        geometry=geometry,
        flow_regime=flow_regime,
        solver=solver,
        validation_type=validation_type,
        reynolds_min=re_min,
        reynolds_max=re_max,
        mach_min=m_min,
        mach_max=m_max,
        keywords=_extract_keywords(text),
        extra=extra,
    )


def merge_metadata(base: DocumentMetadata, overrides: dict | None) -> DocumentMetadata:
    """Apply caller-supplied metadata overrides without inventing values."""
    if not overrides:
        return base
    data = base.to_dict()
    for key, value in overrides.items():
        if value is None:
            continue
        if key in data and key != "extra":
            data[key] = value
        else:
            data["extra"][key] = value
    return DocumentMetadata(**data)
