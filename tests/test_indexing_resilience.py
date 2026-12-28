"""Regression tests for provider rate limits (429), overload (503), partial indexing, and resume."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from backend.main import app, init_app_state, state
from backend.providers.base import (
    LLMProvider,
    LLMResponse,
    ProviderRateLimitError,
    ProviderTransientError,
    compute_backoff_seconds,
)
from backend.providers.manager import ProviderManager


class FlakyRateLimitedProvider(LLMProvider):
    """Fake provider that fails on specific call indices with 429/503 to test resilience and resume."""

    def __init__(self, name: str, fail_on_calls: set[int] | None = None, error_kind: str = "429") -> None:
        self.name = name
        self.model = f"fake-{name}"
        self.fail_on_calls = fail_on_calls or set()
        self.error_kind = error_kind
        self.calls = 0

    def is_configured(self) -> bool:
        return True

    async def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls in self.fail_on_calls:
            if self.error_kind == "429":
                raise ProviderRateLimitError(f"{self.name} rate limit exceeded (429).")
            raise ProviderTransientError(f"{self.name} model temporarily overloaded (503).", status_code=503)

        if "entity extraction engine" in system_prompt.lower():
            if "Alice" in user_prompt:
                payload = {
                    "entities": [
                        {
                            "canonical_name": "Alice Chen",
                            "entity_type": "Person",
                            "description": "Lead engineer on Project Alpha.",
                            "aliases": [],
                            "evidence_excerpt": "Alice Chen leads Project Alpha",
                        },
                        {
                            "canonical_name": "Project Alpha",
                            "entity_type": "Project",
                            "description": "Core ingestion project.",
                            "aliases": [],
                            "evidence_excerpt": "Alice Chen leads Project Alpha",
                        },
                    ]
                }
            else:
                payload = {
                    "entities": [
                        {
                            "canonical_name": "Bob Diaz",
                            "entity_type": "Person",
                            "description": "Security lead on Project Beta.",
                            "aliases": [],
                            "evidence_excerpt": "Bob Diaz leads Project Beta",
                        },
                        {
                            "canonical_name": "Project Beta",
                            "entity_type": "Project",
                            "description": "Security audit project.",
                            "aliases": [],
                            "evidence_excerpt": "Bob Diaz leads Project Beta",
                        },
                    ]
                }
            return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)

        if "relationship extraction engine" in system_prompt.lower():
            if "Alice" in user_prompt:
                payload = {
                    "relationships": [
                        {
                            "source_entity": "Alice Chen",
                            "target_entity": "Project Alpha",
                            "relationship_type": "MANAGES",
                            "description": "Alice Chen leads Project Alpha.",
                            "evidence_excerpt": "Alice Chen leads Project Alpha",
                            "is_inferred": False,
                        }
                    ]
                }
            else:
                payload = {
                    "relationships": [
                        {
                            "source_entity": "Bob Diaz",
                            "target_entity": "Project Beta",
                            "relationship_type": "MANAGES",
                            "description": "Bob Diaz leads Project Beta.",
                            "evidence_excerpt": "Bob Diaz leads Project Beta",
                            "is_inferred": False,
                        }
                    ]
                }
            return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)

        return LLMResponse(text="Summary.", provider=self.name, model=self.model)

    async def verify_connectivity(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model, "configured": True, "ok": True}


def test_compute_backoff_respects_retry_after_and_bounds() -> None:
    b1 = compute_backoff_seconds(0, retry_after_header="3", base_delay=1.5, max_delay=20.0)
    assert 3.0 <= b1 <= 3.5

    b_capped = compute_backoff_seconds(5, retry_after_header="120", base_delay=1.5, max_delay=15.0)
    assert b_capped <= 15.5

    b_exp = compute_backoff_seconds(2, retry_after_header=None, base_delay=1.5, max_delay=20.0)
    assert 6.0 <= b_exp <= 7.5


def test_partial_indexing_and_resume_without_duplicates(temp_settings) -> None:
    init_app_state(custom_settings=temp_settings, allow_fastembed=False)
    # Fail on call 2 for Groq (429) and call 1 for Gemini fallback (503) -> partial completion, no HTTP 500
    groq_flaky = FlakyRateLimitedProvider("groq", fail_on_calls={2}, error_kind="429")
    gemini_flaky = FlakyRateLimitedProvider("gemini", fail_on_calls={1}, error_kind="503")
    state.provider_manager = ProviderManager(
        temp_settings,
        providers={"groq": groq_flaky, "gemini": gemini_flaky},
    )
    client = TestClient(app)

    # Upload 2 small docs
    r_up = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("doc_a.md", b"# Alpha\nAlice Chen leads Project Alpha.\n", "text/markdown")),
            ("files", ("doc_b.md", b"# Beta\nBob Diaz leads Project Beta.\n", "text/markdown")),
        ],
    )
    assert r_up.status_code == 200
    doc_ids = [item["document"]["doc_id"] for item in r_up.json()["uploaded"]]

    # First indexing run: chunk 1 succeeds, chunk 2 fails on both providers
    r_idx1 = client.post(
        "/api/documents/index",
        json={"doc_ids": doc_ids, "external_ai_consent": True, "resume": True, "batch_size": 1},
    )
    assert r_idx1.status_code == 200
    d1 = r_idx1.json()
    assert d1["status"] == "partially_completed"
    assert d1["retryable"] is True
    assert d1["failed_chunks_count"] == 1
    # Alice Chen & Project Alpha from chunk 1 were preserved!
    assert d1["entities_resolved"] >= 2

    # Now providers recover: resume without specifying doc_ids (auto-picks failed/pending)
    groq_flaky.fail_on_calls = set()
    gemini_flaky.fail_on_calls = set()
    r_idx2 = client.post(
        "/api/documents/index",
        json={"doc_ids": [], "external_ai_consent": True, "resume": True, "batch_size": 2},
    )
    assert r_idx2.status_code == 200
    d2 = r_idx2.json()
    assert d2["failed_chunks_count"] == 0
    assert d2["retryable"] is False

    # Verify all 4 entities and 2 relationships exist with NO duplicates
    entities = client.get("/api/graph/entities").json()
    rels = client.get("/api/graph/relationships").json()
    names = [e["canonical_name"] for e in entities]
    assert sorted(names) == ["Alice Chen", "Bob Diaz", "Project Alpha", "Project Beta"]
    assert len(rels) == 2

    docs = client.get("/api/documents").json()
    assert all(d["status"] == "indexed" for d in docs)
