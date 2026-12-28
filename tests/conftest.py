"""Shared pytest fixtures and deterministic fake LLM providers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database import Database
from backend.ingestion.embeddings import LocalEmbeddingService
from backend.main import app, init_app_state, state
from backend.providers.base import LLMProvider, LLMResponse, ProviderError
from backend.providers.manager import ProviderManager


class FakeLLMProvider(LLMProvider):
    """Deterministic fake LLM provider for unit and integration tests."""

    def __init__(
        self,
        name: str = "groq",
        model: str = "fake-model",
        configured: bool = True,
        fail: bool = False,
        truncated: bool = False,
    ) -> None:
        self.name = name
        self.model = model
        self._configured = configured
        self._fail = fail
        self._truncated = truncated

    def is_configured(self) -> bool:
        return self._configured

    async def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> LLMResponse:
        if self._fail:
            raise ProviderError(f"{self.name} simulated failure")

        if "entity extraction engine" in system_prompt.lower():
            payload = {
                "entities": [
                    {
                        "canonical_name": "Elena Rostova",
                        "entity_type": "Person",
                        "description": "Lead architect of Project Nova.",
                        "aliases": ["E. Rostova"],
                        "evidence_excerpt": "Elena Rostova leads Project Nova",
                    },
                    {
                        "canonical_name": "Project Nova",
                        "entity_type": "Project",
                        "description": "Next-generation telemetry pipeline.",
                        "aliases": ["Nova"],
                        "evidence_excerpt": "Project Nova uses Apache Flink",
                    },
                    {
                        "canonical_name": "Apache Flink",
                        "entity_type": "Technology",
                        "description": "Stream processing framework.",
                        "aliases": ["Flink"],
                        "evidence_excerpt": "Project Nova uses Apache Flink",
                    },
                ]
            }
            return LLMResponse(
                text=json.dumps(payload),
                provider=self.name,
                model=self.model,
                truncated=self._truncated,
                finish_reason="length" if self._truncated else "stop",
            )

        if "relationship extraction engine" in system_prompt.lower():
            payload = {
                "relationships": [
                    {
                        "source_entity": "Elena Rostova",
                        "target_entity": "Project Nova",
                        "relationship_type": "MANAGES",
                        "description": "Elena Rostova leads Project Nova.",
                        "evidence_excerpt": "Elena Rostova leads Project Nova",
                        "is_inferred": False,
                    },
                    {
                        "source_entity": "Project Nova",
                        "target_entity": "Apache Flink",
                        "relationship_type": "USES",
                        "description": "Project Nova uses Apache Flink.",
                        "evidence_excerpt": "Project Nova uses Apache Flink",
                        "is_inferred": False,
                    },
                ]
            }
            return LLMResponse(
                text=json.dumps(payload),
                provider=self.name,
                model=self.model,
                truncated=self._truncated,
                finish_reason="length" if self._truncated else "stop",
            )

        return LLMResponse(
            text="Grounded answer based on retrieved evidence [1].",
            provider=self.name,
            model=self.model,
            truncated=self._truncated,
            finish_reason="length" if self._truncated else "stop",
        )

    async def verify_connectivity(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model, "configured": self._configured, "ok": not self._fail}


@pytest.fixture
def temp_settings(tmp_path: Path) -> Settings:
    return Settings(
        database_path=str(tmp_path / "test.db"),
        upload_dir=str(tmp_path / "uploads"),
        export_dir=str(tmp_path / "exports"),
        groq_api_key="",
        gemini_api_key="",
    )


@pytest.fixture
def test_db(temp_settings: Settings) -> Database:
    return Database(temp_settings.db_file)


@pytest.fixture
def test_embedder() -> LocalEmbeddingService:
    # Use deterministic offline hash embeddings in fast unit tests
    return LocalEmbeddingService(allow_fastembed=False)


@pytest.fixture
def client(temp_settings: Settings) -> TestClient:
    init_app_state(custom_settings=temp_settings, allow_fastembed=False)
    state.provider_manager = ProviderManager(
        temp_settings,
        providers={
            "groq": FakeLLMProvider("groq", "fake-groq", configured=True),
            "gemini": FakeLLMProvider("gemini", "fake-gemini", configured=True),
        },
    )
    return TestClient(app)
