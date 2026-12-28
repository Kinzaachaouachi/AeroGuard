"""Central configuration for the AeroGuard RAG service.

Every tunable the implementation plan calls out (embedding/reranker model,
candidate limits, RRF parameters, context limits, thresholds) is exposed here via
environment variables prefixed with ``AEROGUARD_``. Nothing provider-specific is
hardcoded.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# --- unified LLM provider constants -------------------------------------
# One provider configuration is shared by semantic verification and grounded
# answer generation. ``none`` disables the LLM path entirely (the
# deterministic evidence verifier never needs a provider).
LLM_PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434",
    "nvidia": "https://integrate.api.nvidia.com/v1",
}
LLM_PROVIDER_IDENTIFIERS: frozenset[str] = frozenset(
    {"none", *LLM_PROVIDER_DEFAULT_BASE_URLS}
)
LLM_PROVIDERS_REQUIRING_API_KEY: frozenset[str] = frozenset({"openrouter", "nvidia"})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AEROGUARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AeroGuard RAG"
    log_level: str = "INFO"

    # --- storage ---------------------------------------------------------
    data_dir: Path = Path("data")
    database_url: str | None = None
    # Retained for compatibility with optional sqlite-vec deployments.
    vector_backend: str = "numpy"  # "numpy" | "auto"

    # --- document sources -------------------------------------------------
    corpus_dirs: str = ""

    # --- ingestion --------------------------------------------------------
    chunk_parent_words: int = Field(default=350, ge=60)
    chunk_child_words: int = Field(default=120, ge=30)
    chunk_child_overlap: int = Field(default=30, ge=0)
    chunk_min_words: int = Field(default=18, ge=1)
    max_pdf_pages: int = Field(default=0, ge=0)

    # --- embeddings -------------------------------------------------------
    embedding_provider: str = "hashing"
    embedding_model: str = "hashing-512"
    embedding_local_model: str | None = None
    embedding_dim: int = Field(default=384, ge=16)
    embedding_batch_size: int = Field(default=64, ge=1)
    embedding_api_base: str | None = None
    embedding_api_key: str | None = None
    embedding_timeout: float = 30.0

    # --- retrieval --------------------------------------------------------
    lexical_top_k: int = Field(default=60, ge=1)
    dense_top_k: int = Field(default=60, ge=1)
    fusion_top_k: int = Field(default=40, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    final_top_k: int = Field(default=8, ge=1)
    max_context_tokens: int = Field(default=7000, ge=200)
    max_per_document: int = Field(default=5, ge=1)
    dedup_threshold: float = Field(default=0.9, ge=0.0, le=1.0)
    min_relevance_score: float = Field(default=0.0, ge=0.0)
    enable_hierarchical: bool = True
    enable_dedup: bool = True
    bm25_k1: float = Field(default=1.5, ge=0.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    rrf_lexical_weight: float = Field(default=1.0, ge=0.0)
    rrf_dense_weight: float = Field(default=1.0, ge=0.0)

    # --- abstention ---------------------------------------------------------
    abstain_when_out_of_domain: bool = Field(default=True, description="Abstain when query has no matching corpus domain")
    abstain_min_concept_coverage: float = Field(default=0.15, ge=0.0, le=1.0, description="Minimum fraction of query concepts that must appear in retrieved passages")

    # --- evidence assessment -------------------------------------------------
    evidence_entity_coverage_threshold: float = Field(default=1.0, ge=0.0, le=1.0, description="Minimum fraction of query-specific entities that must appear in retrieved passages (1.0 = all required entities must be found)")
    evidence_min_top_passage_score: float = Field(default=0.0, ge=0.0, description="Minimum score for a passage to be considered supporting evidence (0 disables score-based gating)")

    # --- claim-level evidence verification ----------------------------------
    evidence_verification_enabled: bool = Field(default=False, description="Run claim-level evidence verification after retrieval (opt-in; routine retrieval is unchanged)")
    evidence_verification_backend: str = Field(default="deterministic", description="Verification backend: deterministic | mock | semantic | openrouter | ollama | nvidia")
    evidence_verification_abstain: bool = Field(default=True, description="Abstain when essential claims are unsupported/contradicted")
    verifier_enabled: bool = Field(default=False, description="Alias flag enabling semantic verification (opt-in)")
    verifier_fallback: str = Field(default="none", description="Explicit failure fallback: none | deterministic")

    # --- unified LLM provider configuration ---------------------------------
    # One provider configuration shared by evidence verification and grounded
    # answer generation. Provider selection does not depend on which operation
    # is being executed. Independent operation toggles (above) control whether
    # each operation is enabled.
    llm_provider: str = Field(default="none", description="LLM provider: none | openrouter | ollama | nvidia")
    llm_model: str | None = Field(default=None, description="LLM model identifier")
    llm_api_key: str | None = Field(default=None, description="LLM API key (OpenRouter or NVIDIA). Never logged or returned.")
    llm_base_url: str | None = Field(default=None, description="LLM API base URL (provider default when unset)")
    llm_timeout: float = Field(default=60.0, gt=0.0, description="Per-request LLM timeout in seconds")
    llm_max_tokens: int = Field(default=1200, ge=64, description="Maximum LLM completion tokens")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="LLM sampling temperature")

    # --- grounded answer generation (EVAL-05) -------------------------------
    # Opt-in. Uses the unified LLM provider configuration above. Enabling or
    # disabling generation does not change the provider, model, or credentials.
    answer_generation_enabled: bool = Field(default=False, description="Generate a grounded answer after retrieval and evidence assessment (opt-in)")

    # --- reranking --------------------------------------------------------
    reranker_enabled: bool = True
    reranker_provider: str = "lexical"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_api_base: str | None = None
    reranker_api_key: str | None = None
    reranker_timeout: float = 30.0
    reranker_top_n: int = Field(default=40, ge=1)

    # --- api --------------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = 8088

    @field_validator("data_dir", mode="before")
    @classmethod
    def _expand_data_dir(cls, value: object) -> object:
        if isinstance(value, str):
            return Path(value).expanduser()
        return value

    @property
    def corpus_dir_list(self) -> list[Path]:
        parts = [p.strip() for p in self.corpus_dirs.replace(";", ",").split(",")]
        return [Path(p).expanduser() for p in parts if p]

    # --- unified LLM provider helpers ------------------------------------
    @property
    def llm_provider_name(self) -> str:
        """Normalised provider identifier (``none`` when unset)."""
        return (self.llm_provider or "none").strip().lower()

    @property
    def resolved_llm_base_url(self) -> str | None:
        """Configured base URL, or the selected provider's documented default."""
        configured = (self.llm_base_url or "").strip()
        if configured:
            return configured.rstrip("/")
        return LLM_PROVIDER_DEFAULT_BASE_URLS.get(self.llm_provider_name)

    def llm_configuration_problems(self) -> list[str]:
        """Return non-secret configuration problems for the selected provider.

        Used for startup validation and provider diagnostics. Never includes
        credential values, and never raises so that a disabled or *unused*
        provider cannot block startup.
        """
        name = self.llm_provider_name
        if name in {"none", "off", "disabled"}:
            return []
        if name not in LLM_PROVIDER_DEFAULT_BASE_URLS:
            expected = ", ".join(sorted(LLM_PROVIDER_IDENTIFIERS))
            return [
                f"unknown LLM provider {self.llm_provider!r}; expected one of: {expected}"
            ]
        problems: list[str] = []
        if not (self.llm_model or "").strip():
            problems.append(
                f"{name} LLM provider requires AEROGUARD_LLM_MODEL to be set "
                "to a model identifier supported by that provider."
            )
        if name in LLM_PROVIDERS_REQUIRING_API_KEY and not (
            self.llm_api_key or ""
        ).strip():
            problems.append(
                f"{name} LLM provider requires AEROGUARD_LLM_API_KEY to be set "
                "in the backend environment."
            )
        return problems

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        db_path = self.data_dir / "aeroguard.db"
        return f"sqlite:///{db_path.as_posix()}"

    def resolved_db_path(self) -> Path:
        if self.database_url and self.database_url.startswith("sqlite:///"):
            return Path(self.database_url.replace("sqlite:///", "", 1))
        return self.data_dir / "aeroguard.db"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


def reset_settings_cache() -> None:
    get_settings.cache_clear()
