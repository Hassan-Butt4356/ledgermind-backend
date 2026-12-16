"""Application settings.

Every model name, URL and threshold lives here and is read from `.env`
(see `.env.example`). No other module may hard-code them.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration, loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM ---
    llm_provider: Literal["ollama", "openai_compatible"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    debug: bool = False  # true: inside Docker, use the host's Ollama and its models, not the ollama container
    ollama_docker_url: str | None = None  # set by docker-compose: the ollama container's URL
    # llm_model: str = "qwen3:30b-a3b"
    llm_model: str = "qwen3:4b-instruct-2507-q8_0"
    llm_model_insights: str | None = None
    llm_temperature: float = 0.1
    llm_num_ctx: int = 8192
    llm_timeout_s: int = 600  # long multi-month reports take minutes on CPU
    llm_batch_size: int = 15
    llm_thinking: bool = False  # Ollama `think` flag; keep off for qwen3 hybrid models
    openai_compat_base_url: str | None = None
    openai_compat_api_key: str | None = None

    # --- Embeddings ---
    embed_model: str = "qwen3-embedding:0.6b"

    # --- RAG / categorization ---
    rag_top_k: int = 5
    rag_sim_threshold: float = 0.90
    rag_min_agree: int = 4
    review_conf_threshold: float = 0.7

    # --- Anomalies ---
    anomaly_z_threshold: float = 3.5
    anomaly_min_history: int = 10
    duplicate_window_hours: int = 48
    price_hike_pct: float = 10
    surge_ratio: float = 1.5
    # Additions: thresholds the spec states in prose but did not put in .env.
    anomaly_lookback_days: int = 90
    new_merchant_percentile: float = 90
    subscription_min_months: int = 3
    subscription_day_tolerance: int = 5
    surge_lookback_months: int = 3
    severity_medium_cutoff: float = 0.4
    severity_high_cutoff: float = 0.7

    # --- Storage ---
    database_url: str = "sqlite:///./data/ledgermind.db"
    chroma_dir: str = "./data/chroma"

    # --- Misc ---
    default_currency: str = "PKR"
    health_timeout_s: float = 5.0
    max_upload_mb: float = 10.0
    jwt_secret: str | None = Field(None, min_length=32)  # HS256 key; unset = random per process (dev only)
    auth_token_days: int = 30  # how long a login stays valid
    admin_emails: str = ""  # comma-separated; these accounts see the LLM usage dashboard
    auth_min_password: int = 8
    password_reset_minutes: int = 30  # how long a reset link works
    password_reset_url: str | None = None  # frontend page, e.g. https://app.example.com/reset?token={token}
    login_max_attempts: int = 5  # failed logins per email within the window, then 429
    login_max_attempts_per_ip: int = 20  # failed logins per client IP within the window
    login_window_minutes: int = 15
    smtp_host: str | None = None  # unset: reset links are written to the server log (local dev only)
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = None
    smtp_from: str = "LedgerMind <no-reply@localhost>"
    smtp_starttls: bool = True

    @field_validator("jwt_secret", mode="before")
    @classmethod
    def _empty_secret_is_unset(cls, v: object) -> object:
        return v or None

    @property
    def admins(self) -> set[str]:
        """ADMIN_EMAILS as a set of lower-case addresses."""
        return {e.strip().lower() for e in self.admin_emails.split(",") if e.strip()}

    @property
    def ollama_url(self) -> str:
        """The Ollama the app talks to: the compose container unless DEBUG (or not in Docker)."""
        if self.ollama_docker_url and not self.debug:
            return self.ollama_docker_url
        return self.ollama_base_url

    @property
    def insights_model(self) -> str:
        """Model used by the insights writer; falls back to `llm_model`."""
        return self.llm_model_insights or self.llm_model

    @property
    def chroma_collection(self) -> str:
        """Collection name derived from the embedding model, so vectors never mix."""
        slug = self.embed_model.replace(":", "_").replace(".", "_")
        return f"labelled_{slug}"


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings singleton (clear with `get_settings.cache_clear()`)."""
    return Settings()
