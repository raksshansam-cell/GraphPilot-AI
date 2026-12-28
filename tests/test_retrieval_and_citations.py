"""Regression tests for entity matching precision, question decomposition, partial evidence, and used citations."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from backend.main import app, init_app_state, state
from backend.providers.base import LLMProvider, LLMResponse
from backend.providers.manager import ProviderManager


class CitationBehaviorFakeProvider(LLMProvider):
    """Fake provider whose inline citation behavior can be configured per call."""

    def __init__(self, responses: list[str]) -> None:
        self.name = "groq"
        self.model = "fake-groq-cit"
        self.responses = responses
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
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return LLMResponse(text=self.responses[idx], provider=self.name, model=self.model)

    async def verify_connectivity(self) -> dict[str, Any]:
        return {"provider": self.name, "model": self.model, "configured": True, "ok": True}


def test_complex_sentinel_query_excludes_aurora_and_priya_noise(client: TestClient) -> None:
    r_demo = client.post("/api/demo/load")
    assert r_demo.status_code == 200

    # Complex multi-part Sentinel question
    r_q = client.post(
        "/api/query",
        json={
            "question": (
                "Which department and engineer manage Project Sentinel, "
                "what technologies does it use, and which security policy governs Auth Service?"
            ),
            "mode": "multi_hop",
            "top_k": 6,
            "max_hops": 3,
            "external_ai_consent": True,
        },
    )
    assert r_q.status_code == 200
    data = r_q.json()
    assert data["status"] == "completed"

    entity_names = {e["canonical_name"] for e in data["relevant_entities"]}
    path_nodes = {n for p in data["graph_paths"] for n in p["node_names"]}
    assert "Project Sentinel" in entity_names
    assert "Project Aurora" not in entity_names
    assert "Priya Nair" not in entity_names
    assert "Project Aurora" not in path_nodes
    assert "Priya Nair" not in path_nodes

    # FakeLLMProvider cites [1] only -> used_in_answer should distinguish [1] from retrieved-only chunks
    assert len(data["citations"]) >= 2
    used = [c for c in data["citations"] if c["used_in_answer"]]
    retrieved_only = [c for c in data["citations"] if not c["used_in_answer"]]
    assert len(used) == 1
    assert len(retrieved_only) >= 1


def test_partially_supported_question_returns_partially_completed(client: TestClient) -> None:
    client.post("/api/demo/load")

    r_q = client.post(
        "/api/query",
        json={
            "question": "Who manages Project Sentinel and what is Project Sentinel's annual budget in Japanese yen?",
            "mode": "multi_hop",
            "top_k": 6,
            "max_hops": 3,
            "external_ai_consent": False,
        },
    )
    assert r_q.status_code == 200
    data = r_q.json()
    assert data["status"] == "partially_completed"
    assert "Partial Evidence Notice" in data["answer"]


def test_unsupported_questions_remain_insufficient_evidence(client: TestClient) -> None:
    client.post("/api/demo/load")

    for q in (
        "What is Maya Lin's 2026 salary in euros?",
        "Which quantum encryption algorithm does AetherWorks Systems use in its Tokyo data center?",
    ):
        r_q = client.post(
            "/api/query",
            json={
                "question": q,
                "mode": "multi_hop",
                "top_k": 6,
                "max_hops": 3,
                "external_ai_consent": True,
            },
        )
        assert r_q.status_code == 200
        assert r_q.json()["status"] == "insufficient_evidence"


def test_citation_regeneration_succeeds_on_second_attempt(temp_settings) -> None:
    init_app_state(custom_settings=temp_settings, allow_fastembed=False)
    fake = CitationBehaviorFakeProvider(
        responses=[
            "Devon Brooks manages Project Sentinel in Cloud Security.",
            "Devon Brooks manages Project Sentinel in Cloud Security [1].",
        ]
    )
    state.provider_manager = ProviderManager(temp_settings, providers={"groq": fake})
    local_client = TestClient(app)
    local_client.post("/api/demo/load")

    r_q = local_client.post(
        "/api/query",
        json={
            "question": "Who manages Project Sentinel?",
            "mode": "multi_hop",
            "top_k": 5,
            "max_hops": 2,
            "external_ai_consent": True,
        },
    )
    assert r_q.status_code == 200
    data = r_q.json()
    assert fake.calls == 2
    assert data["status"] == "completed"
    assert sum(1 for c in data["citations"] if c["used_in_answer"]) == 1


def test_missing_citations_after_regeneration_marks_partially_completed(temp_settings) -> None:
    init_app_state(custom_settings=temp_settings, allow_fastembed=False)
    fake = CitationBehaviorFakeProvider(
        responses=[
            "Devon Brooks manages Project Sentinel without citations.",
            "Devon Brooks manages Project Sentinel still without citations.",
        ]
    )
    state.provider_manager = ProviderManager(temp_settings, providers={"groq": fake})
    local_client = TestClient(app)
    local_client.post("/api/demo/load")

    r_q = local_client.post(
        "/api/query",
        json={
            "question": "Who manages Project Sentinel?",
            "mode": "multi_hop",
            "top_k": 5,
            "max_hops": 2,
            "external_ai_consent": True,
        },
    )
    assert r_q.status_code == 200
    data = r_q.json()
    assert fake.calls == 2  # Bounded to 1 regeneration attempt
    assert data["status"] == "partially_completed"
    assert any("without valid inline citations" in w for w in data["warnings"])
    assert all(not c["used_in_answer"] for c in data["citations"])

