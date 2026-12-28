"""Tests for GraphRAG benchmark evaluation metrics."""

from __future__ import annotations

import pytest

from backend.demo.loader import load_synthetic_demo_workspace
from backend.evaluation.runner import run_benchmark_evaluation
from backend.graph.engine import KnowledgeGraphEngine
from backend.providers.manager import ProviderManager
from backend.schemas import ResearchMode


@pytest.mark.asyncio
async def test_benchmark_evaluation_metrics(temp_settings, test_db, test_embedder) -> None:
    engine = KnowledgeGraphEngine(test_db)
    load_synthetic_demo_workspace(temp_settings, test_db, engine, test_embedder)
    pm = ProviderManager(temp_settings)

    report = await run_benchmark_evaluation(
        mode=ResearchMode.MULTI_HOP,
        settings=temp_settings,
        db=test_db,
        engine=engine,
        embedder=test_embedder,
        provider_manager=pm,
        top_k=6,
        max_hops=4,
        use_llm=False,
    )
    assert report.total_questions == 16
    assert report.entity_f1 == 1.0
    assert report.relationship_f1 == 1.0
    assert report.retrieval_recall_at_k > 0.7
    assert report.abstention_accuracy == 1.0
    assert report.citation_validity == 1.0

    # Baseline semantic RAG comparison
    sem_report = await run_benchmark_evaluation(
        mode=ResearchMode.SEMANTIC_RAG,
        settings=temp_settings,
        db=test_db,
        engine=engine,
        embedder=test_embedder,
        provider_manager=pm,
        top_k=6,
        max_hops=3,
        use_llm=False,
    )
    assert sem_report.total_questions == 16
    assert sem_report.mode == ResearchMode.SEMANTIC_RAG
