"""Benchmark evaluation runner computing real retrieval, extraction, and abstention metrics."""

from __future__ import annotations

import uuid
from typing import Any

from backend.config import Settings
from backend.database import Database
from backend.demo.loader import load_benchmark_questions, load_ground_truth_fixture
from backend.extraction.entity_extractor import normalize_entity_name
from backend.graph.engine import KnowledgeGraphEngine
from backend.ingestion.embeddings import LocalEmbeddingService
from backend.providers.manager import ProviderManager
from backend.schemas import EvaluationMetricsReport, QueryRequest, ResearchMode, WorkflowStatus
from backend.workflows.query_graph import build_query_workflow, format_query_response


def _prf1(predicted: set[Any], gold: set[Any]) -> tuple[float, float, float]:
    if not predicted and not gold:
        return 1.0, 1.0, 1.0
    if not predicted or not gold:
        return 0.0, 0.0, 0.0
    tp = len(predicted & gold)
    p = tp / len(predicted)
    r = tp / len(gold)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def compute_graph_extraction_quality(db: Database) -> dict[str, float]:
    """Compare current graph entities and relationships against the synthetic ground-truth fixture."""
    gt = load_ground_truth_fixture()
    gold_entities = {normalize_entity_name(e["canonical_name"]) for e in gt["entities"]}
    pred_entities = {normalize_entity_name(e.canonical_name) for e in db.list_entities()}
    ep, er, ef1 = _prf1(pred_entities, gold_entities)

    gold_rels = {
        (normalize_entity_name(r["source"]), r["type"].upper(), normalize_entity_name(r["target"]))
        for r in gt["relationships"]
    }
    pred_rels = {
        (normalize_entity_name(r.source_name), r.relationship_type.upper(), normalize_entity_name(r.target_name))
        for r in db.list_relationships()
    }
    rp, rr, rf1 = _prf1(pred_rels, gold_rels)

    return {
        "entity_precision": ep,
        "entity_recall": er,
        "entity_f1": ef1,
        "relationship_precision": rp,
        "relationship_recall": rr,
        "relationship_f1": rf1,
    }


async def run_benchmark_evaluation(
    mode: ResearchMode,
    settings: Settings,
    db: Database,
    engine: KnowledgeGraphEngine,
    embedder: LocalEmbeddingService,
    provider_manager: ProviderManager,
    top_k: int = 6,
    max_hops: int = 3,
    use_llm: bool = False,
) -> EvaluationMetricsReport:
    """Execute all benchmark questions for a given research mode and compute actual metrics."""
    questions = load_benchmark_questions()
    workflow = build_query_workflow(settings, db, engine, embedder, provider_manager)
    ext_quality = compute_graph_extraction_quality(db)

    answerable_count = 0
    unanswerable_count = 0
    recall_hits = 0
    mrr_sum = 0.0
    multi_hop_total = 0
    multi_hop_hits = 0
    total_citations = 0
    verified_citations = 0
    abstention_correct = 0
    latencies: list[float] = []
    per_question: list[dict[str, Any]] = []

    for q in questions:
        req = QueryRequest(
            question=q["question"],
            mode=mode,
            top_k=top_k,
            max_hops=max_hops,
            external_ai_consent=use_llm,
        )
        final_state = await workflow.ainvoke({"request": req})
        resp = format_query_response(final_state, db)
        latencies.append(resp.latency_ms)

        retrieved_docs = [c.filename for c in resp.citations]
        expected_docs = set(q.get("expected_docs") or [])

        # Citation validity
        for cit in resp.citations:
            total_citations += 1
            if cit.verified:
                verified_citations += 1

        if q["answerable"]:
            answerable_count += 1
            # Recall@K: whether at least one expected document appears in retrieved citations
            hit = bool(expected_docs & set(retrieved_docs)) if expected_docs else bool(resp.citations)
            if hit:
                recall_hits += 1
            # MRR: reciprocal rank of first matching expected document
            rr = 0.0
            for rank, fname in enumerate(retrieved_docs, start=1):
                if fname in expected_docs:
                    rr = 1.0 / rank
                    break
            mrr_sum += rr

            # Multi-hop path correctness: all expected_path nodes appear in retrieved paths or entities
            exp_path = [normalize_entity_name(x) for x in (q.get("expected_path") or [])]
            path_matched = True
            if exp_path:
                multi_hop_total += 1
                path_nodes = {
                    normalize_entity_name(n)
                    for p in resp.graph_paths
                    for n in p.node_names
                } | {normalize_entity_name(e.canonical_name) for e in resp.relevant_entities}
                path_matched = all(node in path_nodes for node in exp_path)
                if path_matched:
                    multi_hop_hits += 1
        else:
            unanswerable_count += 1
            abstained = (
                resp.status == WorkflowStatus.INSUFFICIENT_EVIDENCE
                or "insufficient evidence" in resp.answer.lower()
            )
            if abstained:
                abstention_correct += 1
            hit = abstained
            path_matched = abstained

        per_question.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "answerable": q["answerable"],
                "status": resp.status.value,
                "hit": hit,
                "path_matched": path_matched,
                "citations_count": len(resp.citations),
                "latency_ms": resp.latency_ms,
            }
        )

    report = EvaluationMetricsReport(
        run_id=f"eval_{uuid.uuid4().hex[:10]}",
        dataset_name="AetherWorks Systems Synthetic Benchmark (16 questions)",
        mode=mode,
        total_questions=len(questions),
        entity_precision=ext_quality["entity_precision"],
        entity_recall=ext_quality["entity_recall"],
        entity_f1=ext_quality["entity_f1"],
        relationship_precision=ext_quality["relationship_precision"],
        relationship_recall=ext_quality["relationship_recall"],
        relationship_f1=ext_quality["relationship_f1"],
        retrieval_recall_at_k=round(recall_hits / max(1, answerable_count), 4),
        mrr=round(mrr_sum / max(1, answerable_count), 4),
        multi_hop_path_accuracy=round(multi_hop_hits / max(1, multi_hop_total), 4),
        citation_validity=round(verified_citations / max(1, total_citations), 4) if total_citations else 1.0,
        abstention_accuracy=round(abstention_correct / max(1, unanswerable_count), 4),
        avg_latency_ms=round(sum(latencies) / max(1, len(latencies)), 2),
        per_question=per_question,
        methodology_notes=(
            f"Evaluated {len(questions)} questions ({answerable_count} answerable, {unanswerable_count} unanswerable) "
            f"in mode='{mode.value}' with top_k={top_k}, max_hops={max_hops}. "
            "Recall@K and MRR are computed over answerable questions; Abstention Accuracy over unanswerable questions."
        ),
    )
    db.save_evaluation_result(
        run_id=report.run_id,
        dataset_name=report.dataset_name,
        mode=report.mode.value,
        report_json=report.model_dump_json(),
        created_at=report.created_at,
    )
    return report
