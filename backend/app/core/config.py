"""Application configuration loaded and validated from environment variables."""

from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["development", "test", "staging", "production"]
LogFormat = Literal["json", "console"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
RetrievalModeSetting = Literal["dense", "keyword", "hybrid"]
RerankerProviderSetting = Literal["none", "lexical", "http"]
RateLimitBackendSetting = Literal["redis", "memory"]
TracingProviderSetting = Literal["none", "langfuse"]

_DEFAULT_DEV_JWT_SECRET = "dev-only-insecure-jwt-secret-change-me-32b"  # noqa: S105


class Settings(BaseSettings):
    """Validated runtime settings for the backend service."""

    model_config = SettingsConfigDict(
        env_file=("../.env", ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(
        default="Enterprise AI Knowledge & Workflow Platform",
        min_length=1,
    )
    environment: Environment = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    readiness_check_timeout_seconds: float = Field(default=2.0, ge=0.5, le=10.0)

    jwt_secret_key: str = Field(default=_DEFAULT_DEV_JWT_SECRET, min_length=32)
    jwt_algorithm: Literal["HS256"] = "HS256"
    access_token_expire_minutes: int = Field(default=30, ge=5, le=1440)
    refresh_token_expire_days: int = Field(default=7, ge=1, le=90)

    storage_local_root: str = Field(default="./storage", min_length=1)
    max_upload_size_bytes: int = Field(
        default=20 * 1024 * 1024,
        ge=1024,
        le=100 * 1024 * 1024,
    )
    ocr_enabled: bool = True
    ocr_languages: str = Field(default="eng+fas", min_length=2, max_length=64)
    ocr_dpi: int = Field(default=200, ge=100, le=400)

    celery_broker_url: str = ""
    celery_result_backend: str = ""
    celery_max_retries: int = Field(default=3, ge=0, le=10)
    celery_retry_backoff_seconds: int = Field(default=10, ge=1, le=300)

    llm_api_base_url: str = Field(default="https://api.openai.com/v1", min_length=1)
    llm_api_key: str = ""
    llm_model: str = Field(default="gpt-4o-mini", min_length=1)
    llm_timeout_seconds: float = Field(default=60.0, ge=1.0, le=300.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=16384)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_input_cost_per_1m_tokens: float = Field(default=0.15, ge=0.0)
    llm_output_cost_per_1m_tokens: float = Field(default=0.60, ge=0.0)

    embedding_api_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = Field(default="text-embedding-3-small", min_length=1)
    embedding_model_version: str = Field(default="v1", min_length=1)
    embedding_dimension: int = Field(default=1536, ge=4, le=8192)
    embedding_batch_size: int = Field(default=64, ge=1, le=512)
    embedding_timeout_seconds: float = Field(default=30.0, ge=1.0, le=120.0)
    embedding_cost_per_1m_tokens: float = Field(default=0.02, ge=0.0)

    rag_default_top_k: int = Field(default=5, ge=1, le=20)
    rag_max_top_k: int = Field(default=20, ge=1, le=50)
    rag_min_similarity_score: float = Field(default=0.25, ge=-1.0, le=1.0)
    rag_retrieval_mode: RetrievalModeSetting = "hybrid"
    rag_rrf_k: int = Field(default=60, ge=1, le=500)
    rag_reranker_provider: RerankerProviderSetting = "lexical"
    rag_reranker_api_base_url: str = ""
    rag_reranker_api_key: str = ""
    rag_reranker_model: str = Field(default="bge-reranker-v2-m3", min_length=1)
    rag_reranker_timeout_seconds: float = Field(default=20.0, ge=1.0, le=120.0)
    rag_max_context_tokens: int = Field(default=3000, ge=256, le=32000)
    rag_enable_followup_rewrite: bool = True
    conversation_max_window_messages: int = Field(default=6, ge=2, le=40)
    conversation_max_memory_tokens: int = Field(default=600, ge=128, le=8000)

    approval_default_ttl_minutes: int = Field(default=60, ge=1, le=10080)
    tool_default_timeout_seconds: float = Field(default=30.0, ge=0.1, le=300.0)
    tool_allowed_names: str = ""

    rate_limit_enabled: bool = True
    rate_limit_backend: RateLimitBackendSetting = "redis"
    rate_limit_fail_open: bool = True
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    rate_limit_auth_per_window: int = Field(default=20, ge=1, le=10000)
    rate_limit_ai_per_window: int = Field(default=30, ge=1, le=10000)
    rate_limit_default_per_window: int = Field(default=120, ge=1, le=50000)

    retention_audit_logs_days: int = Field(default=365, ge=7, le=3650)
    retention_conversations_days: int = Field(default=90, ge=1, le=3650)
    retention_workflow_runs_days: int = Field(default=180, ge=1, le=3650)
    retention_ingestion_jobs_days: int = Field(default=30, ge=1, le=3650)
    tracing_enabled: bool = False
    tracing_provider: TracingProviderSetting = "langfuse"
    tracing_redact_content: bool = True
    tracing_timeout_seconds: float = Field(default=5.0, ge=0.5, le=30.0)
    langfuse_base_url: str = Field(default="http://localhost:3002", min_length=1)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    tracing_langsmith_enabled: bool = False
    langsmith_api_url: str = Field(default="https://api.smith.langchain.com", min_length=1)
    langsmith_api_key: str = ""
    langsmith_project: str = Field(default="enterprise-ai-platform", min_length=1)

    log_level: LogLevel = "INFO"
    log_format: LogFormat = "json"

    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    database_url: str = Field(
        default="postgresql+psycopg://app_user:change_me_local_only@localhost:5432/enterprise_ai",
        min_length=1,
    )
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_echo: bool = False

    redis_url: str = Field(
        default="redis://localhost:6379/0",
        min_length=1,
    )

    @field_validator("api_v1_prefix")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        if not value.startswith("/"):
            raise ValueError("API_V1_PREFIX must start with '/'.")
        return value.rstrip("/")

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        if not value.startswith(("postgresql://", "postgresql+psycopg://")):
            raise ValueError("DATABASE_URL must use a PostgreSQL scheme.")
        return value

    @field_validator("redis_url")
    @classmethod
    def validate_redis_url(cls, value: str) -> str:
        if not value.startswith(("redis://", "rediss://")):
            raise ValueError("REDIS_URL must use a redis:// or rediss:// scheme.")
        return value

    @model_validator(mode="after")
    def validate_environment_constraints(self) -> Self:
        if self.environment == "production" and self.debug:
            raise ValueError("DEBUG cannot be enabled when ENVIRONMENT=production.")
        if self.environment == "production" and "change_me_local_only" in self.database_url:
            raise ValueError("Production DATABASE_URL cannot use the default local credential.")
        if self.environment == "production" and self.jwt_secret_key == _DEFAULT_DEV_JWT_SECRET:
            raise ValueError("Production JWT_SECRET_KEY cannot use the default local secret.")
        if self.rag_default_top_k > self.rag_max_top_k:
            raise ValueError("RAG_DEFAULT_TOP_K cannot exceed RAG_MAX_TOP_K.")
        if self.conversation_max_memory_tokens >= self.rag_max_context_tokens:
            raise ValueError("CONVERSATION_MAX_MEMORY_TOKENS must be below RAG_MAX_CONTEXT_TOKENS.")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        """Return configured CORS origins as a normalized list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def tool_allowlist_set(self) -> set[str] | None:
        """Return optional global tool allowlist, or None if all registered tools are permitted."""
        names = {item.strip() for item in self.tool_allowed_names.split(",") if item.strip()}
        return names or None

    @property
    def resolved_embedding_api_base_url(self) -> str:
        """Return embedding API base URL, falling back to the primary LLM base URL."""
        return (self.embedding_api_base_url or self.llm_api_base_url).rstrip("/")

    @property
    def resolved_embedding_api_key(self) -> str:
        """Return embedding API key, falling back to the primary LLM API key."""
        return self.embedding_api_key or self.llm_api_key

    @property
    def resolved_celery_broker_url(self) -> str:
        """Return Celery broker URL, falling back to REDIS_URL."""
        return self.celery_broker_url or self.redis_url

    @property
    def resolved_celery_result_backend(self) -> str:
        """Return Celery result backend URL, falling back to REDIS_URL."""
        return self.celery_result_backend or self.redis_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached, validated Settings instance."""
    return Settings()
