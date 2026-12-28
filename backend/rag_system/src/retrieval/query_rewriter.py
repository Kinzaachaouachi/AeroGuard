"""Query rewriting that preserves engineering meaning and numeric constraints."""
from __future__ import annotations

import re

from ..schemas.retrieval import QueryAnalysis
from ..text_utils import tokenize

_QUESTION_WORDS = {
    "what", "which", "how", "why", "when", "where", "who", "compare", "find",
    "explain", "describe", "list", "give", "show", "does", "do", "is", "are",
    "used", "using", "use", "between", "and", "the", "of", "for", "in", "on",
    "to", "with", "a", "an", "are", "there", "any", "studies", "study", "paper",
    "papers", "research", "literature",
}

_SYNONYMS: dict[str, list[str]] = {
    "minimization": ["reduction", "minimisation", "optimum"],
    "minimisation": ["minimization", "reduction"],
    "reduction": ["minimization", "decrease"],
    "aeroelastic": ["aeroelasticity"],
    "aeroelasticity": ["aeroelastic"],
    "topology": ["topological"],
    "flutter": ["aeroelastic instability"],
    "surrogate": ["metamodel", "response surface"],
    "neural": ["deep", "learning"],
    "drag": ["aerodynamic drag"],
    "comparison": ["compare"],
    "framework": ["architecture", "platform"],
    "limitations": ["drawbacks", "uncertainty"],
}


class QueryRewriter:
    def __init__(self, max_variants: int = 4) -> None:
        self.max_variants = max(1, max_variants)

    def rewrite(self, analysis: QueryAnalysis) -> list[str]:
        query = analysis.original_query
        variants: list[str] = [query]

        if analysis.acronyms:
            expanded = self._expand_acronyms(query, analysis.acronyms)
            if expanded != query:
                variants.append(expanded)

        concepts = self._concept_query(query)
        if concepts and concepts.lower() != query.lower():
            variants.append(concepts)

        synonym = self._synonym_query(query)
        if synonym != query:
            variants.append(synonym)

        deduped: list[str] = []
        seen: set[str] = set()
        for variant in variants:
            key = re.sub(r"\s+", " ", variant.strip().lower())
            if key and key not in seen:
                seen.add(key)
                deduped.append(variant.strip())
            if len(deduped) >= self.max_variants:
                break
        return deduped

    @staticmethod
    def _expand_acronyms(query: str, acronyms: dict[str, str]) -> str:
        result = query
        for acronym, expansion in acronyms.items():
            result = re.sub(rf"\b{re.escape(acronym)}\b", expansion, result)
            result = re.sub(rf"\b{re.escape(acronym.lower())}\b", expansion, result)
        return result

    @staticmethod
    def _concept_query(query: str) -> str:
        words = query.split()
        kept: list[str] = []
        for word in words:
            bare = re.sub(r"[^a-zA-Z0-9.\-]", "", word).lower()
            if not bare or bare in _QUESTION_WORDS:
                # Keep numbers and numeric constraints even when stripping fillers.
                if not re.search(r"\d", word):
                    continue
            kept.append(word.strip("?,;:"))
        concept = " ".join(w for w in kept if w)
        return concept or query

    @staticmethod
    def _synonym_query(query: str) -> str:
        tokens = query.split()
        additions: list[str] = []
        for token in tokens:
            bare = re.sub(r"[^a-zA-Z0-9\-]", "", token).lower()
            additions.extend(_SYNONYMS.get(bare, []))
        if not additions:
            return query
        return query + " " + " ".join(dict.fromkeys(additions))


def query_tokens(text: str) -> list[str]:
    return tokenize(text)
