"""9-node LangGraph Indexing Workflow with controlled batching, checkpointing, and resume."""

from __future__ import annotations

import time
import uuid
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.config import Settings
from backend.database import Database
from backend.extraction.entity_extractor import (
    extract_entities_resilient,
    normalize_entity_name,
    stable_entity_id,
)
from backend.extraction.rel_extractor import extract_relationships_resilient, stable_rel_id
from backend.extraction.validator import excerpt_exists_in_text
from backend.graph.communities import detect_communities, summarize_communities_with_llm
from backend.graph.engine import KnowledgeGraphEngine
from backend.ingestion.chunker import chunk_segments
from backend.ingestion.embeddings import LocalEmbeddingService
from backend.ingestion.extractors import ExtractionError, extract_document_segments
from backend.providers.manager import ProviderManager
from backend.schemas import (
    ChunkRecord,
    CommunityRecord,
    DocumentRecord,
    EntityRecord,
    RelationshipRecord,
    WorkflowStatus,
    WorkflowTraceStep,
)
from backend.security import has_prompt_injection_signals


class IndexingState(TypedDict, total=False):
    doc_ids: list[str]
    provider: str
    chunk_size: int
    chunk_overlap: int
    resume: bool
    batch_size: int
    documents: list[DocumentRecord]
    segments_by_doc: dict[str, list[Any]]
    chunks: list[ChunkRecord]
    raw_entities: list[EntityRecord]
    raw_relationships: list[RelationshipRecord]
    validated_entities: list[EntityRecord]
    validated_relationships: list[RelationshipRecord]
    resolved_entities: list[EntityRecord]
    communities: list[CommunityRecord]
    failed_chunks: dict[str, str]
    retryable: bool
    trace: list[dict[str, Any]]
    warnings: list[str]
    status: str
    error: str | None


def _add_trace(
    state: IndexingState,
    node: str,
    status: WorkflowStatus,
    t0: float,
    details: str = "",
    warning: str | None = None,
) -> list[dict[str, Any]]:
    trace = list(state.get("trace") or [])
    trace.append(
        WorkflowTraceStep(
            node_name=node,
            status=status,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            details=details,
            warning=warning,
        ).model_dump()
    )
    return trace


def _merge_entity_lists(existing: list[EntityRecord], incoming: list[EntityRecord]) -> list[EntityRecord]:
    by_id: dict[str, EntityRecord] = {e.entity_id: e for e in existing}
    for ent in incoming:
        if ent.entity_id in by_id:
            prev = by_id[ent.entity_id]
            prev.source_doc_ids = list(dict.fromkeys(prev.source_doc_ids + ent.source_doc_ids))
            prev.source_chunk_ids = list(dict.fromkeys(prev.source_chunk_ids + ent.source_chunk_ids))
            prev.evidence_excerpts = list(dict.fromkeys(prev.evidence_excerpts + ent.evidence_excerpts))
            prev.aliases = list(dict.fromkeys(prev.aliases + ent.aliases))
            if len(ent.description) > len(prev.description):
                prev.description = ent.description
        else:
            by_id[ent.entity_id] = ent
    return list(by_id.values())


def _merge_rel_lists(existing: list[RelationshipRecord], incoming: list[RelationshipRecord]) -> list[RelationshipRecord]:
    by_id: dict[str, RelationshipRecord] = {r.rel_id: r for r in existing}
    for rel in incoming:
        if rel.rel_id in by_id:
            prev = by_id[rel.rel_id]
            prev.source_doc_ids = list(dict.fromkeys(prev.source_doc_ids + rel.source_doc_ids))
            prev.source_chunk_ids = list(dict.fromkeys(prev.source_chunk_ids + rel.source_chunk_ids))
            prev.evidence_excerpts = list(dict.fromkeys(prev.evidence_excerpts + rel.evidence_excerpts))
            prev.is_inferred = prev.is_inferred and rel.is_inferred
        else:
            by_id[rel.rel_id] = rel
    return list(by_id.values())


def build_indexing_workflow(
    settings: Settings,
    db: Database,
    engine: KnowledgeGraphEngine,
    embedder: LocalEmbeddingService,
    provider_manager: ProviderManager,
):
    """Compile the 9-node bounded LangGraph indexing workflow with resume support."""

    async def document_analyzer(state: IndexingState) -> IndexingState:
        t0 = time.perf_counter()
        docs: list[DocumentRecord] = []
        segments_by_doc: dict[str, list[Any]] = {}
        warnings = list(state.get("warnings") or [])
        resume = state.get("resume", True)

        for did in state.get("doc_ids", []):
            doc = db.get_document(did)
            if not doc:
                warnings.append(f"Document {did} not found.")
                continue
            if not resume:
                db.reset_chunk_progress(did)

            file_path = settings.uploads_path / doc.filename
            if not file_path.exists():
                doc.status = "failed"
                doc.error_message = "Stored file missing on disk."
                db.upsert_document(doc)
                warnings.append(f"{doc.original_filename}: missing on disk.")
                continue
            try:
                segs = extract_document_segments(file_path, doc.file_type)
                for s in segs:
                    if has_prompt_injection_signals(s.text):
                        warnings.append(
                            f"Prompt-injection pattern flagged in '{doc.original_filename}' (treated as untrusted data)."
                        )
                        break
                segments_by_doc[did] = segs
                doc.status = "indexing"
                doc.error_message = None
                db.upsert_document(doc)
                docs.append(doc)
            except ExtractionError as exc:
                doc.status = "failed"
                doc.error_message = str(exc)
                db.upsert_document(doc)
                warnings.append(f"{doc.original_filename}: {exc}")

        status = WorkflowStatus.COMPLETED if docs else WorkflowStatus.FAILED
        return {
            "documents": docs,
            "segments_by_doc": segments_by_doc,
            "warnings": warnings,
            "failed_chunks": {},
            "retryable": False,
            "status": status.value,
            "trace": _add_trace(state, "Document Analyzer", status, t0, f"Analyzed {len(docs)} document(s)."),
        }

    async def text_chunker(state: IndexingState) -> IndexingState:
        t0 = time.perf_counter()
        if state.get("status") == WorkflowStatus.FAILED.value:
            return {
                "chunks": [],
                "trace": _add_trace(state, "Text Chunker", WorkflowStatus.FAILED, t0, "Skipped: no valid documents."),
            }

        all_chunks: list[ChunkRecord] = []
        csize = state.get("chunk_size") or settings.chunk_size
        coverlap = state.get("chunk_overlap") or settings.chunk_overlap
        resume = state.get("resume", True)
        reused = 0

        for doc in state.get("documents", []):
            existing_chunks = db.get_chunks(doc_ids=[doc.doc_id]) if resume else []
            if existing_chunks:
                missing_emb = [c for c in existing_chunks if not c.embedding]
                if missing_emb:
                    vecs = embedder.embed_texts([c.text for c in missing_emb])
                    for c, v in zip(missing_emb, vecs):
                        c.embedding = v
                    db.replace_chunks_for_doc(doc.doc_id, existing_chunks)
                all_chunks.extend(existing_chunks)
                reused += len(existing_chunks)
                continue

            segs = state.get("segments_by_doc", {}).get(doc.doc_id, [])
            doc_chunks = chunk_segments(
                doc.doc_id, doc.original_filename, segs, chunk_size=csize, chunk_overlap=coverlap
            )
            if doc_chunks:
                vecs = embedder.embed_texts([c.text for c in doc_chunks])
                for c, v in zip(doc_chunks, vecs):
                    c.embedding = v
                db.replace_chunks_for_doc(doc.doc_id, doc_chunks)
                doc.chunk_count = len(doc_chunks)
                db.upsert_document(doc)
                all_chunks.extend(doc_chunks)

        return {
            "chunks": all_chunks,
            "trace": _add_trace(
                state,
                "Text Chunker",
                WorkflowStatus.COMPLETED,
                t0,
                f"Prepared {len(all_chunks)} chunk(s) ({reused} reused from checkpoint).",
            ),
        }

    async def entity_extraction_agent(state: IndexingState) -> IndexingState:
        t0 = time.perf_counter()
        chunks = state.get("chunks") or []
        if not chunks:
            return {
                "raw_entities": [],
                "trace": _add_trace(state, "Entity Extraction Agent", WorkflowStatus.FAILED, t0, "No chunks to extract."),
            }

        resume = state.get("resume", True)
        doc_ids = [d.doc_id for d in state.get("documents", [])]
        progress_map = db.get_chunk_progress_map(doc_ids) if resume else {}
        pending_chunks = [c for c in chunks if not progress_map.get(c.chunk_id, {}).get("entities_done")]
        chunk_doc_map = {c.chunk_id: c.doc_id for c in chunks}

        # Load any previously persisted entities for these documents so resume preserves them
        existing_db_entities = db.list_entities()
        doc_id_set = set(doc_ids)
        prior_entities = [e for e in existing_db_entities if set(e.source_doc_ids) & doc_id_set]

        batch_size = state.get("batch_size") or settings.llm_batch_size
        delay = settings.llm_batch_delay_seconds if provider_manager.any_configured() else 0.0

        def on_batch(batch_ents: list[EntityRecord], completed_cids: list[str]) -> None:
            if batch_ents:
                merged_checkpoint = _merge_entity_lists(db.list_entities(), batch_ents)
                db.upsert_entities(merged_checkpoint)
            for cid in completed_cids:
                db.mark_chunk_progress(cid, chunk_doc_map[cid], entities_done=True, last_error=None)

        outcome = await extract_entities_resilient(
            pending_chunks,
            provider_manager,
            preferred_provider=state.get("provider", "auto"),
            batch_size=batch_size,
            batch_delay_seconds=delay,
            on_batch_complete=on_batch,
        )

        failed_chunks = dict(state.get("failed_chunks") or {})
        for cid, err in outcome.failed_chunks.items():
            failed_chunks[cid] = err
            db.mark_chunk_progress(cid, chunk_doc_map[cid], entities_done=False, last_error=err)

        combined_entities = _merge_entity_lists(prior_entities, outcome.entities)
        warnings = list(state.get("warnings") or []) + outcome.warnings
        retryable = bool(state.get("retryable")) or outcome.retryable_failure

        st = (
            WorkflowStatus.PARTIALLY_COMPLETED
            if (outcome.truncated or outcome.failed_chunks)
            else WorkflowStatus.COMPLETED
        )
        skipped = len(chunks) - len(pending_chunks)
        return {
            "raw_entities": combined_entities,
            "warnings": warnings,
            "failed_chunks": failed_chunks,
            "retryable": retryable,
            "trace": _add_trace(
                state,
                "Entity Extraction Agent",
                st,
                t0,
                f"Extracted {len(outcome.entities)} new ({len(combined_entities)} total), {skipped} skipped, {len(outcome.failed_chunks)} failed.",
            ),
        }

    async def relationship_extraction_agent(state: IndexingState) -> IndexingState:
        t0 = time.perf_counter()
        chunks = state.get("chunks") or []
        entities = state.get("raw_entities") or []
        if not chunks or not entities:
            return {
                "raw_relationships": [],
                "trace": _add_trace(
                    state, "Relationship Extraction Agent", WorkflowStatus.COMPLETED, t0, "0 relationships (no entity pairs)."
                ),
            }

        resume = state.get("resume", True)
        doc_ids = [d.doc_id for d in state.get("documents", [])]
        progress_map = db.get_chunk_progress_map(doc_ids) if resume else {}
        pending_chunks = [
            c
            for c in chunks
            if not progress_map.get(c.chunk_id, {}).get("relationships_done")
            and c.chunk_id not in (state.get("failed_chunks") or {})
        ]
        chunk_doc_map = {c.chunk_id: c.doc_id for c in chunks}

        doc_id_set = set(doc_ids)
        prior_rels = [r for r in db.list_relationships() if set(r.source_doc_ids) & doc_id_set]

        batch_size = state.get("batch_size") or settings.llm_batch_size
        delay = settings.llm_batch_delay_seconds if provider_manager.any_configured() else 0.0

        def on_batch(batch_rels: list[RelationshipRecord], completed_cids: list[str]) -> None:
            if batch_rels:
                merged_checkpoint = _merge_rel_lists(db.list_relationships(), batch_rels)
                db.upsert_relationships(merged_checkpoint)
            for cid in completed_cids:
                db.mark_chunk_progress(cid, chunk_doc_map[cid], relationships_done=True, last_error=None)

        outcome = await extract_relationships_resilient(
            pending_chunks,
            entities,
            provider_manager,
            preferred_provider=state.get("provider", "auto"),
            batch_size=batch_size,
            batch_delay_seconds=delay,
            on_batch_complete=on_batch,
        )

        failed_chunks = dict(state.get("failed_chunks") or {})
        for cid, err in outcome.failed_chunks.items():
            failed_chunks[cid] = err
            db.mark_chunk_progress(cid, chunk_doc_map[cid], relationships_done=False, last_error=err)

        combined_rels = _merge_rel_lists(prior_rels, outcome.relationships)
        warnings = list(state.get("warnings") or []) + outcome.warnings
        retryable = bool(state.get("retryable")) or outcome.retryable_failure

        st = (
            WorkflowStatus.PARTIALLY_COMPLETED
            if (outcome.truncated or outcome.failed_chunks)
            else WorkflowStatus.COMPLETED
        )
        skipped = len(chunks) - len(pending_chunks)
        return {
            "raw_relationships": combined_rels,
            "warnings": warnings,
            "failed_chunks": failed_chunks,
            "retryable": retryable,
            "trace": _add_trace(
                state,
                "Relationship Extraction Agent",
                st,
                t0,
                f"Extracted {len(outcome.relationships)} new ({len(combined_rels)} total), {skipped} skipped, {len(outcome.failed_chunks)} failed.",
            ),
        }

    async def evidence_validator(state: IndexingState) -> IndexingState:
        t0 = time.perf_counter()
        chunk_map = {c.chunk_id: c for c in (state.get("chunks") or [])}
        valid_ents: list[EntityRecord] = []
        valid_ent_ids: set[str] = set()
        warnings = list(state.get("warnings") or [])

        for ent in state.get("raw_entities") or []:
            # Entities loaded from prior checkpoint may reference chunks in DB
            grounded = any(
                (cid not in chunk_map) or excerpt_exists_in_text(ex, chunk_map[cid].text)
                for cid in ent.source_chunk_ids
                for ex in ent.evidence_excerpts
            )
            if grounded or not ent.evidence_excerpts:
                valid_ents.append(ent)
                valid_ent_ids.add(ent.entity_id)
            else:
                warnings.append(f"Evidence Validator dropped ungrounded entity '{ent.canonical_name}'.")

        valid_rels: list[RelationshipRecord] = []
        for rel in state.get("raw_relationships") or []:
            if rel.source_entity_id not in valid_ent_ids or rel.target_entity_id not in valid_ent_ids:
                continue
            grounded = any(
                (cid not in chunk_map) or excerpt_exists_in_text(ex, chunk_map[cid].text)
                for cid in rel.source_chunk_ids
                for ex in rel.evidence_excerpts
            )
            if grounded:
                valid_rels.append(rel)
            else:
                warnings.append(f"Evidence Validator dropped ungrounded edge '{rel.source_name} -> {rel.target_name}'.")

        return {
            "validated_entities": valid_ents,
            "validated_relationships": valid_rels,
            "warnings": warnings,
            "trace": _add_trace(
                state,
                "Evidence Validator",
                WorkflowStatus.COMPLETED,
                t0,
                f"Validated {len(valid_ents)} entities, {len(valid_rels)} relationships.",
            ),
        }

    async def entity_resolution_agent(state: IndexingState) -> IndexingState:
        t0 = time.perf_counter()
        existing_db_entities = {e.entity_id: e for e in db.list_entities()}
        existing_lookup = {
            (e.entity_type, normalize_entity_name(e.canonical_name)): e.entity_id
            for e in existing_db_entities.values()
        }

        id_remap: dict[str, str] = {}
        merged: list[EntityRecord] = []
        for ent in state.get("validated_entities") or []:
            key = (ent.entity_type, normalize_entity_name(ent.canonical_name))
            target_id = existing_lookup.get(key) or stable_entity_id(ent.canonical_name, ent.entity_type)
            id_remap[ent.entity_id] = target_id
            if target_id in existing_db_entities:
                prev = existing_db_entities[target_id]
                prev.source_doc_ids = list(dict.fromkeys(prev.source_doc_ids + ent.source_doc_ids))
                prev.source_chunk_ids = list(dict.fromkeys(prev.source_chunk_ids + ent.source_chunk_ids))
                prev.evidence_excerpts = list(dict.fromkeys(prev.evidence_excerpts + ent.evidence_excerpts))
                prev.aliases = list(dict.fromkeys(prev.aliases + ent.aliases))
                if len(ent.description) > len(prev.description):
                    prev.description = ent.description
                merged.append(prev)
            else:
                ent.entity_id = target_id
                merged.append(ent)

        remapped_rels: list[RelationshipRecord] = []
        for rel in state.get("validated_relationships") or []:
            sid = id_remap.get(rel.source_entity_id, rel.source_entity_id)
            tid = id_remap.get(rel.target_entity_id, rel.target_entity_id)
            rel.source_entity_id = sid
            rel.target_entity_id = tid
            rel.rel_id = stable_rel_id(sid, tid, rel.relationship_type)
            remapped_rels.append(rel)

        return {
            "resolved_entities": merged,
            "validated_relationships": remapped_rels,
            "trace": _add_trace(
                state, "Entity Resolution Agent", WorkflowStatus.COMPLETED, t0, f"Resolved {len(merged)} entities."
            ),
        }

    async def knowledge_graph_builder(state: IndexingState) -> IndexingState:
        t0 = time.perf_counter()
        ents = state.get("resolved_entities") or []
        rels = state.get("validated_relationships") or []
        if ents:
            db.upsert_entities(ents)
        if rels:
            db.upsert_relationships(rels)
        engine.rebuild_from_db()
        engine.compute_metrics_and_persist()

        progress_map = db.get_chunk_progress_map([d.doc_id for d in state.get("documents", [])])
        all_db_ents = db.list_entities()
        all_db_rels = db.list_relationships()

        for doc in state.get("documents", []):
            doc_chunks = db.get_chunks(doc_ids=[doc.doc_id])
            doc_ents = sum(1 for e in all_db_ents if doc.doc_id in e.source_doc_ids)
            doc_rels = sum(1 for r in all_db_rels if doc.doc_id in r.source_doc_ids)
            doc.entity_count = doc_ents
            doc.relationship_count = doc_rels

            if not doc_chunks:
                doc.status = "failed"
            else:
                all_done = all(
                    progress_map.get(c.chunk_id, {}).get("entities_done")
                    and progress_map.get(c.chunk_id, {}).get("relationships_done")
                    for c in doc_chunks
                )
                any_done = any(
                    progress_map.get(c.chunk_id, {}).get("entities_done")
                    or progress_map.get(c.chunk_id, {}).get("relationships_done")
                    for c in doc_chunks
                )
                err_msgs = [
                    progress_map[c.chunk_id]["last_error"]
                    for c in doc_chunks
                    if c.chunk_id in progress_map and progress_map[c.chunk_id].get("last_error")
                ]
                if all_done:
                    doc.status = "indexed"
                    doc.error_message = None
                elif any_done:
                    doc.status = "partially_indexed"
                    doc.error_message = err_msgs[0] if err_msgs else "Partial indexing due to provider error (resumable)."
                else:
                    doc.status = "failed"
                    doc.error_message = err_msgs[0] if err_msgs else "Indexing failed (retryable)."
            db.upsert_document(doc)

        return {
            "trace": _add_trace(
                state,
                "Knowledge Graph Builder",
                WorkflowStatus.COMPLETED,
                t0,
                f"Graph now has {engine.graph.number_of_nodes()} nodes, {engine.graph.number_of_edges()} edges.",
            ),
        }

    async def community_detection_node(state: IndexingState) -> IndexingState:
        t0 = time.perf_counter()
        comms = detect_communities(engine, db)
        return {
            "communities": comms,
            "trace": _add_trace(
                state, "Community Detection", WorkflowStatus.COMPLETED, t0, f"Detected {len(comms)} communities."
            ),
        }

    async def community_summary_agent(state: IndexingState) -> IndexingState:
        t0 = time.perf_counter()
        comms = state.get("communities") or []
        updated_comms, w = await summarize_communities_with_llm(
            comms, engine, db, provider_manager, preferred_provider=state.get("provider", "auto")
        )
        warnings = list(state.get("warnings") or []) + w
        failed_chunks = state.get("failed_chunks") or {}
        docs = state.get("documents") or []

        if failed_chunks and not (state.get("resolved_entities") or []):
            final_status = WorkflowStatus.FAILED.value
        elif failed_chunks or warnings:
            final_status = WorkflowStatus.PARTIALLY_COMPLETED.value
        else:
            final_status = WorkflowStatus.COMPLETED.value

        trace = _add_trace(
            state,
            "Community Summary Agent",
            WorkflowStatus.COMPLETED,
            t0,
            f"Summarized {len(updated_comms)} communities.",
        )
        db.save_workflow_log(
            log_id=f"idx_{uuid.uuid4().hex[:10]}",
            workflow_type="indexing",
            status=final_status,
            trace=trace,
            summary=f"Indexed {len(docs)} doc(s), {len(updated_comms)} communities, {len(failed_chunks)} failed chunk(s).",
        )
        return {
            "communities": updated_comms,
            "warnings": warnings,
            "status": final_status,
            "trace": trace,
        }

    graph = StateGraph(IndexingState)
    graph.add_node("document_analyzer", document_analyzer)
    graph.add_node("text_chunker", text_chunker)
    graph.add_node("entity_extraction_agent", entity_extraction_agent)
    graph.add_node("relationship_extraction_agent", relationship_extraction_agent)
    graph.add_node("evidence_validator", evidence_validator)
    graph.add_node("entity_resolution_agent", entity_resolution_agent)
    graph.add_node("knowledge_graph_builder", knowledge_graph_builder)
    graph.add_node("community_detection", community_detection_node)
    graph.add_node("community_summary_agent", community_summary_agent)

    graph.add_edge(START, "document_analyzer")
    graph.add_edge("document_analyzer", "text_chunker")
    graph.add_edge("text_chunker", "entity_extraction_agent")
    graph.add_edge("entity_extraction_agent", "relationship_extraction_agent")
    graph.add_edge("relationship_extraction_agent", "evidence_validator")
    graph.add_edge("evidence_validator", "entity_resolution_agent")
    graph.add_edge("entity_resolution_agent", "knowledge_graph_builder")
    graph.add_edge("knowledge_graph_builder", "community_detection")
    graph.add_edge("community_detection", "community_summary_agent")
    graph.add_edge("community_summary_agent", END)

    return graph.compile()
