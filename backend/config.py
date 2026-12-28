"""Application configuration and secret redaction."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    groq_model: str = Field(default="openai/gpt-oss-20b", alias="GROQ_MODEL")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    default_provider: str = Field(default="auto", alias="DEFAULT_PROVIDER")

    database_path: str = Field(default="data/db/graphpilot.db", alias="DATABASE_PATH")
    upload_dir: str = Field(default="data/uploads", alias="UPLOAD_DIR")
    export_dir: str = Field(default="data/exports", alias="EXPORT_DIR")

    max_upload_size_mb: int = Field(default=20, alias="MAX_UPLOAD_SIZE_MB")
    chunk_size: int = Field(default=900, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")
    max_hop_depth: int = Field(default=3, alias="MAX_HOP_DEPTH")
    llm_timeout_seconds: int = Field(default=45, alias="LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=3, alias="LLM_MAX_RETRIES")
    llm_batch_size: int = Field(default=3, alias="LLM_BATCH_SIZE")
    llm_batch_delay_seconds: float = Field(default=0.5, alias="LLM_BATCH_DELAY_SECONDS")

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def db_file(self) -> Path:
        p = self.resolve_path(self.database_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def uploads_path(self) -> Path:
        p = self.resolve_path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def exports_path(self) -> Path:
        p = self.resolve_path(self.export_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def redacted_summary(self) -> dict[str, object]:
        return {
            "host": self.host,
            "port": self.port,
            "groq_configured": bool(self.groq_api_key.strip()),
            "gemini_configured": bool(self.gemini_api_key.strip()),
            "groq_model": self.groq_model,
            "gemini_model": self.gemini_model,
            "default_provider": self.default_provider,
            "max_upload_size_mb": self.max_upload_size_mb,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "max_hop_depth": self.max_hop_depth,
            "llm_timeout_seconds": self.llm_timeout_seconds,
            "llm_max_retries": self.llm_max_retries,
        }


def redact_secrets(text: str, settings: Settings | None = None) -> str:
    """Mask any configured API keys or bearer tokens from logs/errors."""
    if not text:
        return text
    s = settings or get_settings()
    result = text
    for secret in (s.groq_api_key, s.gemini_api_key, os.environ.get("GROQ_API_KEY", ""), os.environ.get("GEMINI_API_KEY", "")):
        sec = secret.strip()
        if sec and len(sec) >= 6:
            result = result.replace(sec, "[REDACTED]")
    return result


@lru_cache
def get_settings() -> Settings:
    return Settings()
