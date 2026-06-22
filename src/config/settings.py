"""
Central configuration loader.

All values are read from environment variables. In Cloudera AI Workbench (CAI),
set these via Project Settings > Environment Variables. For local development,
copy .env.example to .env and fill in values — python-dotenv loads it
automatically when Settings() is instantiated.

No defaults that contain credentials are provided here. Missing required values
raise a clear error at startup rather than failing silently later.
"""

import os
from functools import lru_cache
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Impala
    # ------------------------------------------------------------------
    impala_host: str = Field(..., description="Impala server hostname or IP")
    impala_port: int = Field(21050, description="Impala HiveServer2 port")
    impala_database: str = Field("default", description="Default Impala database")
    impala_user: str = Field(..., description="Impala login username")
    impala_password: str = Field(default="", description="Impala password (LDAP auth)")
    impala_auth_mode: str = Field("ldap", description="Auth mode: ldap | kerberos | plain")

    @field_validator("impala_auth_mode")
    @classmethod
    def validate_auth_mode(cls, v: str) -> str:
        allowed = {"ldap", "kerberos", "plain"}
        if v.lower() not in allowed:
            raise ValueError(f"IMPALA_AUTH_MODE must be one of {allowed}, got '{v}'")
        return v.lower()

    # ------------------------------------------------------------------
    # Qdrant
    # ------------------------------------------------------------------
    qdrant_url: str = Field("http://localhost:6333", description="Qdrant HTTP base URL")
    qdrant_collection: str = Field("regulation_chunks", description="Qdrant collection name")
    qdrant_vector_dim: int = Field(1024, description="Embedding vector dimension — must match embedding model output. bge-m3=1024, multilingual-e5-base=768")

    # ------------------------------------------------------------------
    # CAI Model Deployment Endpoints
    # TODO: Set these after deploying models via CAI Model Deployment.
    # ------------------------------------------------------------------
    ml_forecast_endpoint_url: str = Field(default="", description="ML Forecasting Model Deployment endpoint URL")
    ml_forecast_endpoint_api_key: str = Field(default="", description="API key for ML forecast endpoint")

    llm_endpoint_url: str = Field(default="", description="LLM Model Deployment endpoint URL")
    llm_endpoint_api_key: str = Field(default="", description="API key for LLM endpoint")

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------
    embedding_endpoint_url: str = Field(default="", description="GPU embedding endpoint URL (empty = use local CPU fallback)")
    embedding_endpoint_api_key: str = Field(default="", description="API key for embedding endpoint")

    # ------------------------------------------------------------------
    # File Storage
    # ------------------------------------------------------------------
    file_storage_path: str = Field("/data/pdf_storage", description="Root path for raw PDF file storage (not Impala)")

    # ------------------------------------------------------------------
    # Application URLs
    # ------------------------------------------------------------------
    openwebui_base_url: str = Field("http://localhost:8080", description="Open WebUI base URL")
    tool_server_base_url: str = Field("http://localhost:8000", description="MCP/OpenAPI Tool Server base URL")

    # ------------------------------------------------------------------
    # SQLite Session Memory
    # ------------------------------------------------------------------
    sqlite_db_path: str = Field("/data/memory/session.db", description="SQLite DB path for lightweight chat session storage")

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    log_level: str = Field("INFO", description="Logging level: DEBUG | INFO | WARNING | ERROR")

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR"}
        if v.upper() not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {allowed}, got '{v}'")
        return v.upper()

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------
    @property
    def impala_use_ssl(self) -> bool:
        return self.impala_auth_mode == "kerberos"

    @property
    def embedding_use_local(self) -> bool:
        """True when no GPU embedding endpoint is configured — falls back to CPU local model."""
        return not self.embedding_endpoint_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance. Call this everywhere instead of instantiating Settings() directly."""
    return Settings()
