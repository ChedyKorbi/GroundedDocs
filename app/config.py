"""Application configuration.

Centralizes all runtime settings behind Pydantic Settings so nothing is
hardcoded and every value is overridable via environment variables or `.env`.
"""

from functools import lru_cache

from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PREFIX = "GROUNDEDDOCS_"


class ModelRegistry(BaseModel):
    """Single source of truth for model identities used by the pipeline.

    Versions are resolved at load time and recorded per-query so every answer
    is traceable to the exact artifacts that produced it (see Phase 5).
    """

    embedding_model_id: str = "intfloat/multilingual-e5-large"
    embedding_dim: int = 1024
    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    judge_model: str = "openai/gpt-oss-20b"
    safety_model: str = "openai/gpt-oss-safeguard-20b"
    reranker_cross_encoder_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_llm_judge_model: str = "openai/gpt-oss-20b"


class Settings(BaseSettings):
    """Runtime settings for the GroundedDocs service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix=ENV_PREFIX,
        # GROUNDEDDOCS_MODELS_LLM_MODEL -> models.llm_model
        env_nested_delimiter="_",
        env_nested_max_split=1,
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "GroundedDocs"
    app_version: str = "0.1.0"
    environment: str = "development"

    # Security: API key auth enforced from Phase 5 onward; when unset the
    # service runs open (local development only).
    api_key: str | None = None

    # Access rights: API key -> groups, as JSON: {"key-hr": ["hr"], "key-admin": ["*"]}.
    # `*` is the admin role. When set, only these keys (and `api_key`, as admin) work.
    access_keys: dict[str, list[str]] = Field(default_factory=dict)

    # Key the MCP server uses to identify itself; it gets that key's rights.
    mcp_api_key: str | None = None

    # Rate limiting (Phase 5)
    api_rate_limit_max: int = 60
    api_rate_limit_window_seconds: int = 60

    # Observability
    querylog_path: str = "data/query_log.db"

    # CORS origins (Phase 8 dashboard)
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    # Containerization / one-command startup
    seed_on_boot: bool = True
    seed_samples_dir: str = "data/samples"

    log_level: str = "INFO"

    groq_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(f"{ENV_PREFIX}GROQ_API_KEY", "GROQ_API_KEY"),
    )

    # Comma-separated list of Groq API keys (round-robin). Each Groq key shares
    # its organization's daily token budget, so keys from DIFFERENT
    # organizations multiply the available quota for long eval runs.
    groq_api_keys_raw: str = Field(
        default="",
        validation_alias=AliasChoices(f"{ENV_PREFIX}GROQ_API_KEYS", "GROQ_API_KEYS"),
    )

    @property
    def effective_groq_keys(self) -> list[str]:
        keys = [k.strip() for k in self.groq_api_keys_raw.split(",") if k.strip()]
        if not keys and self.groq_api_key:
            keys = [self.groq_api_key]
        return keys

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "groundeddocs_chunks"

    reranker_mode: str = "auto"  # auto | cross_encoder | llm_judge

    # Hybrid retrieval
    retrieval_dense_k: int = 20
    retrieval_sparse_k: int = 20
    retrieval_fused_k: int = 10
    fusion_rrf_k: int = 60
    fusion_dense_weight: float = 1.0
    fusion_sparse_weight: float = 1.0

    # Grounded generation
    # Includes the model's hidden reasoning tokens.
    generation_max_tokens: int = 2048
    generation_reasoning_effort: str = "low"  # low | medium | high (gpt-oss models)
    generation_temperature: float = 0.0
    generation_context_k: int = 6
    generation_insufficient_sentinel: str = "INSUFFICIENT_INFORMATION"

    # Ingestion pipeline
    ingestion_chunk_size: int = 512
    ingestion_overlap: int = 50
    ingestion_default_strategy: str = "structure"  # fixed | structure | semantic
    dedup_threshold: float = 0.95
    dedup_mode: str = "skip"  # skip | flag
    dedup_scope: str = "all"  # all | same_document
    dedup_top_k: int = 5
    # Hold back documents that look like they give orders to the assistant.
    ingestion_quarantine: bool = True
    # The company's own domains. When set, uploads that point anywhere else are held back.
    trusted_domains: list[str] = Field(default_factory=list)

    models: ModelRegistry = ModelRegistry()

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings singleton (cached)."""
    return Settings()
