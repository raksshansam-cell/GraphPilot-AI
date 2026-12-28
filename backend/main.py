"""FastAPI application and REST API endpoints for GraphPilot AI."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from backend import __version__
from backend.config import Settings, get_settings, redact_secrets
from backend.database import Database
from backend.demo.loader import load_synthetic_demo_workspace
from backend.evaluation.runner import run_benchmark_evaluation
from backend.graph.communities import detect_communities
from backend.graph.engine import KnowledgeGraphEngine
from backend.ingestion.embeddings import LocalEmbeddingService
from backend.ingestion.extractors import ExtractionError, compute_sha256, extract_document_segments
from backend.providers.manager import ProviderManager
from backend.schemas import (
    ConsentStatus,
    DocumentRecord,
    EntityType,
    IndexRequest,
    QueryRequest,
    ResearchMode,
)
from backend.security import ensure_within_directory, require_external_ai_consent, sanitize_filename
from backend.workflows.indexing_graph import build_indexing_workflow
from backend.workflows.query_graph import build_query_workflow, format_query_response


class AppState:
    settings: Settings
    db: Database
    engine: KnowledgeGraphEngine
    embedder: LocalEmbeddingService
    provider_manager: ProviderManager


state = AppState()


def init_app_state(custom_settings: Settings | None = None, allow_fastembed: bool = True) -> None:
    s = custom_settings or get_settings()
    state.settings = s
    state.db = Database(s.db_file)
    state.engine = KnowledgeGraphEngine(state.db)
    state.embedder = LocalEmbeddingService(allow_fastembed=allow_fastembed)
    state.provider_manager = ProviderManager(s)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_app_state()
    yield


app = FastAPI(
    title="GraphPilot AI — Knowledge Graph RAG Intelligence System",
    version=__version__,
    description=(
        "Independent Knowledge Graph RAG platform inspired by Microsoft GraphRAG concepts, "
        "built with FastAPI, LangGraph, NetworkX, SQLite, FastEmbed, Groq, and Gemini."
    ),
    lifespan=lifespan,
)

# Localhost-only CORS for Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "graph_nodes": state.engine.graph.number_of_nodes(),
        "graph_edges": state.engine.graph.number_of_edges(),
        "providers": state.provider_manager.status_summary(),
        "config": state.settings.redacted_summary(),
        "consent": state.db.get_consent().model_dump(),
    }


@app.get("/api/providers/verify")
async def verify_providers() -> dict[str, Any]:
    results = await state.provider_manager.verify_all()
    return {"providers": results}


@app.get("/api/privacy/consent")
def get_consent() -> ConsentStatus:
    return state.db.get_consent()


@app.post("/api/privacy/consent")
def update_consent(granted: bool = Form(...)) -> ConsentStatus:
    return state.db.set_consent(granted)


@app.post("/api/demo/load")
def load_demo(reset: bool = True) -> dict[str, Any]:
    return load_synthetic_demo_workspace(state.settings, state.db, state.engine, state.embedder, reset_existing=reset)


@app.get("/api/documents")
def list_documents(workspace_id: str = "default") -> list[DocumentRecord]:
    return state.db.list_documents(workspace_id=workspace_id)


@app.post("/api/documents/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    workspace_id: str = Form("default"),
) -> dict[str, Any]:
    max_bytes = state.settings.max_upload_size_mb * 1024 * 1024
    uploaded: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    for file in files:
        try:
            safe_stored, clean_display = sanitize_filename(file.filename or "upload.txt")
            content = await file.read()
            if len(content) == 0:
                rejected.append({"filename": clean_display, "reason": "File is empty."})
                continue
            if len(content) > max_bytes:
                rejected.append(
                    {"filename": clean_display, "reason": f"Exceeds max size of {state.settings.max_upload_size_mb} MB."}
                )
                continue

            sha = compute_sha256(content)
            existing = state.db.get_document_by_sha256(sha, workspace_id=workspace_id)
            if existing:
                uploaded.append({"document": existing.model_dump(), "deduplicated": True})
                continue

            dest_path = ensure_within_directory(state.settings.uploads_path, state.settings.uploads_path / safe_stored)
            dest_path.write_bytes(content)

            ext = Path(clean_display).suffix.lstrip(".").lower()
            # Pre-validate extractability immediately so scanned PDFs / empty docs fail loudly
            try:
                extract_document_segments(dest_path, ext)
            except ExtractionError as exc:
                dest_path.unlink(missing_ok=True)
                rejected.append({"filename": clean_display, "reason": str(exc)})
                continue

            doc_id = f"doc_{uuid.uuid4().hex[:12]}"
            rec = DocumentRecord(
                doc_id=doc_id,
                filename=safe_stored,
                original_filename=clean_display,
                file_type=ext,
                sha256=sha,
                size_bytes=len(content),
                status="uploaded",
                is_demo=False,
                workspace_id=workspace_id,
            )
            state.db.upsert_document(rec)
            uploaded.append({"document": rec.model_dump(), "deduplicated": False})
        except HTTPException as http_exc:
            rejected.append({"filename": file.filename or "unknown", "reason": str(http_exc.detail)})

    return {"uploaded": uploaded, "rejected": rejected}


@app.get("/api/documents/{doc_id}/preview")
def preview_document(doc_id: str) -> dict[str, Any]:
    doc = state.db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    chunks = state.db.get_chunks(doc_ids=[doc_id])
    if chunks:
        preview_text = "\n\n---\n\n".join(c.text for c in chunks[:5])
    else:
        file_path = ensure_within_directory(state.settings.uploads_path, state.settings.uploads_path / doc.filename)
        if not file_path.exists():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found on disk.")
        segs = extract_document_segments(file_path, doc.file_type)
        preview_text = "\n\n".join(s.text for s in segs[:3])[:4000]
    return {"document": doc.model_dump(), "preview": preview_text, "chunks": [c.model_dump(exclude={"embedding"}) for c in chunks]}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, Any]:
    doc = state.db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    file_path = ensure_within_directory(state.settings.uploads_path, state.settings.uploads_path / doc.filename)
    file_path.unlink(missing_ok=True)
    cleanup = state.db.delete_document_and_cleanup_provenance(doc_id)
    state.engine.rebuild_from_db()
    state.engine.compute_metrics_and_persist()
    detect_communities(state.engine, state.db)
    return {"deleted_doc_id": doc_id, **cleanup}


@app.post("/api/documents/index")
async def index_documents(req: IndexRequest) -> dict[str, Any]:
    require_external_ai_consent(req.external_ai_consent, state.db.get_consent().external_ai_consent_granted)
    if not state.provider_manager.any_configured():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No LLM provider configured (GROQ_API_KEY or GEMINI_API_KEY). Load synthetic demo or configure a key.",
        )
    doc_ids = req.doc_ids or [
        d.doc_id
        for d in state.db.list_documents()
        if not d.is_demo and d.status in {"uploaded", "indexing", "partially_indexed", "failed"}
    ]
    if not doc_ids:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No pending or failed documents selected for indexing.")

    workflow = build_indexing_workflow(
        state.settings, state.db, state.engine, state.embedder, state.provider_manager
    )
    try:
        result = await workflow.ainvoke(
            {
                "doc_ids": doc_ids,
                "provider": req.provider,
                "chunk_size": req.chunk_size,
                "chunk_overlap": req.chunk_overlap,
                "resume": req.resume,
                "batch_size": req.batch_size,
            }
        )
    except Exception as exc:
        safe_err = redact_secrets(str(exc), state.settings)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Indexing interrupted by transient error (progress preserved, safe to resume): {safe_err}",
        ) from exc

    failed_chunks = result.get("failed_chunks") or {}
    return {
        "status": result.get("status"),
        "retryable": bool(result.get("retryable", False)) or bool(failed_chunks),
        "chunks_created": len(result.get("chunks") or []),
        "entities_resolved": len(result.get("resolved_entities") or []),
        "relationships_validated": len(result.get("validated_relationships") or []),
        "communities_detected": len(result.get("communities") or []),
        "failed_chunks_count": len(failed_chunks),
        "failed_chunks": failed_chunks,
        "warnings": [redact_secrets(w, state.settings) for w in (result.get("warnings") or [])],
        "trace": result.get("trace") or [],
    }


@app.get("/api/graph/stats")
def graph_stats() -> dict[str, Any]:
    return state.engine.stats()


@app.get("/api/graph/entities")
def list_entities(
    search: str = "",
    entity_type: EntityType | None = None,
    community_id: str | None = None,
    limit: int = Query(default=200, ge=1, le=500),
) -> list[dict[str, Any]]:
    types = [entity_type] if entity_type else None
    ents = state.engine.filter_entities(search=search, entity_types=types, community_id=community_id, limit=limit)
    return [e.model_dump() for e in ents]


@app.get("/api/graph/entities/{entity_id}")
def get_entity_details(entity_id: str) -> dict[str, Any]:
    ent = state.engine.entities_by_id.get(entity_id)
    if not ent:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Entity not found.")
    nbrs, rels = state.engine.get_neighbors(entity_id, max_hops=1)
    return {
        "entity": ent.model_dump(),
        "neighbors": [n.model_dump() for n in nbrs],
        "relationships": [r.model_dump() for r in rels],
    }


@app.get("/api/graph/relationships")
def list_relationships(
    relationship_type: str | None = None,
    limit: int = Query(default=300, ge=1, le=1000),
) -> list[dict[str, Any]]:
    rels = list(state.engine.rels_by_id.values())
    if relationship_type:
        rels = [r for r in rels if r.relationship_type.upper() == relationship_type.upper()]
    return [r.model_dump() for r in rels[:limit]]


@app.get("/api/graph/neighbors/{entity_id}")
def entity_neighbors(entity_id: str, max_hops: int = Query(default=1, ge=1, le=3)) -> dict[str, Any]:
    if entity_id not in state.engine.entities_by_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Entity not found.")
    nodes, rels = state.engine.get_neighbors(entity_id, max_hops=max_hops)
    return {"nodes": [n.model_dump() for n in nodes], "edges": [r.model_dump() for r in rels]}


@app.get("/api/graph/shortest-path")
def shortest_path(
    source_id: str,
    target_id: str,
    max_hops: int = Query(default=4, ge=1, le=4),
) -> dict[str, Any]:
    path = state.engine.shortest_path(source_id, target_id, max_hops=max_hops)
    if not path:
        return {"found": False, "path": None}
    return {"found": True, "path": path.model_dump()}


@app.get("/api/graph/communities")
def list_communities() -> list[dict[str, Any]]:
    return [c.model_dump() for c in state.db.list_communities()]


@app.get("/api/graph/communities/{community_id}")
def get_community(community_id: str) -> dict[str, Any]:
    comm = state.db.get_community(community_id)
    if not comm:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Community not found.")
    nodes = [state.engine.entities_by_id[eid].model_dump() for eid in comm.member_entity_ids if eid in state.engine.entities_by_id]
    edges = [state.engine.rels_by_id[rid].model_dump() for rid in comm.internal_rel_ids if rid in state.engine.rels_by_id]
    return {"community": comm.model_dump(), "nodes": nodes, "edges": edges}


@app.get("/api/graph/export")
def export_graph(format: str = Query(default="json", pattern="^(json|graphml)$")):
    if format == "graphml":
        xml = state.engine.export_graphml()
        return PlainTextResponse(content=xml, media_type="application/xml")
    return PlainTextResponse(content=state.engine.export_json(), media_type="application/json")


@app.post("/api/query")
async def query_graph(req: QueryRequest):
    # Enforce consent if live LLM providers are configured and consent is explicitly requested/missing
    if state.provider_manager.any_configured() and req.external_ai_consent:
        state.db.set_consent(True)
    workflow = build_query_workflow(
        state.settings, state.db, state.engine, state.embedder, state.provider_manager
    )
    final_state = await workflow.ainvoke({"request": req})
    return format_query_response(final_state, state.db)


@app.get("/api/history")
def get_query_history(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
    return state.db.list_query_history(limit=limit)


@app.get("/api/logs")
def get_workflow_logs(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
    return state.db.list_workflow_logs(limit=limit)


@app.post("/api/evaluation/run")
async def run_evaluation(
    mode: ResearchMode = ResearchMode.MULTI_HOP,
    top_k: int = Query(default=6, ge=1, le=20),
    max_hops: int = Query(default=3, ge=1, le=4),
    use_llm: bool = False,
):
    if use_llm:
        require_external_ai_consent(True, state.db.get_consent().external_ai_consent_granted)
    if state.engine.graph.number_of_nodes() == 0:
        load_synthetic_demo_workspace(state.settings, state.db, state.engine, state.embedder, reset_existing=False)
    report = await run_benchmark_evaluation(
        mode=mode,
        settings=state.settings,
        db=state.db,
        engine=state.engine,
        embedder=state.embedder,
        provider_manager=state.provider_manager,
        top_k=top_k,
        max_hops=max_hops,
        use_llm=use_llm,
    )
    return report.model_dump()


@app.get("/api/evaluation/results")
def list_evaluation_results(limit: int = Query(default=20, ge=1, le=50)) -> list[dict[str, Any]]:
    return state.db.list_evaluation_results(limit=limit)
