"""Loads the synthetic AetherWorks Systems demo dataset and ground-truth fixture."""

from __future__ import annotations

import json
import shutil
from typing import Any

from backend.config import PROJECT_ROOT, Settings
from backend.database import Database
from backend.extraction.entity_extractor import normalize_entity_name, stable_entity_id
from backend.extraction.rel_extractor import normalize_rel_type, stable_rel_id
from backend.graph.communities import detect_communities
from backend.graph.engine import KnowledgeGraphEngine
from backend.ingestion.chunker import chunk_segments
from backend.ingestion.embeddings import LocalEmbeddingService
from backend.ingestion.extractors import compute_sha256, extract_document_segments
from backend.schemas import DocumentRecord, EntityRecord, EntityType, RelationshipRecord

DEMO_DIR = PROJECT_ROOT / "data" / "demo"


def load_ground_truth_fixture() -> dict[str, Any]:
    gt_path = DEMO_DIR / "ground_truth.json"
    return json.loads(gt_path.read_text(encoding="utf-8"))


def load_benchmark_questions() -> list[dict[str, Any]]:
    bm_path = DEMO_DIR / "benchmarks.json"
    return json.loads(bm_path.read_text(encoding="utf-8"))


def load_synthetic_demo_workspace(
    settings: Settings,
    db: Database,
    engine: KnowledgeGraphEngine,
    embedder: LocalEmbeddingService,
    reset_existing: bool = True,
) -> dict[str, Any]:
    """Load the 9 synthetic demo documents and prebuilt ground-truth fixture graph."""
    if reset_existing:
        db.clear_all_graph_data()

    gt = load_ground_truth_fixture()
    doc_files = sorted(p for p in DEMO_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt", ".csv"})

    doc_map_by_name: dict[str, DocumentRecord] = {}
    all_chunks = []

    for idx, src_path in enumerate(doc_files, start=1):
        raw_bytes = src_path.read_bytes()
        sha = compute_sha256(raw_bytes)
        doc_id = f"demo_doc_{idx:02d}"
        stored_name = f"{doc_id}_{src_path.name}"
        dest_path = settings.uploads_path / stored_name
        shutil.copyfile(src_path, dest_path)

        segs = extract_document_segments(dest_path, src_path.suffix)
        chunks = chunk_segments(
            doc_id,
            src_path.name,
            segs,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        vecs = embedder.embed_texts([c.text for c in chunks])
        for c, v in zip(chunks, vecs):
            c.embedding = v

        doc_rec = DocumentRecord(
            doc_id=doc_id,
            filename=stored_name,
            original_filename=src_path.name,
            file_type=src_path.suffix.lstrip("."),
            sha256=sha,
            size_bytes=len(raw_bytes),
            status="indexed",
            chunk_count=len(chunks),
            is_demo=True,
            workspace_id="default",
        )
        db.upsert_document(doc_rec)
        db.replace_chunks_for_doc(doc_id, chunks)
        doc_map_by_name[src_path.name] = doc_rec
        all_chunks.extend(chunks)

    # Build fixture entities with grounded chunk provenance
    entities_by_norm: dict[str, EntityRecord] = {}
    entities: list[EntityRecord] = []

    for item in gt["entities"]:
        etype = EntityType(item["entity_type"])
        eid = stable_entity_id(item["canonical_name"], etype)
        doc_name = item.get("doc", "")
        doc_rec = doc_map_by_name.get(doc_name)

        # Find chunks mentioning this entity
        matching_chunks = [
            c for c in all_chunks
            if item["canonical_name"].lower() in c.text.lower()
            or any(al.lower() in c.text.lower() for al in item.get("aliases", []))
        ]
        if not matching_chunks and doc_rec:
            matching_chunks = [c for c in all_chunks if c.doc_id == doc_rec.doc_id][:1]

        doc_ids = list(dict.fromkeys(([doc_rec.doc_id] if doc_rec else []) + [c.doc_id for c in matching_chunks]))
        chunk_ids = [c.chunk_id for c in matching_chunks[:4]]
        excerpts = [c.text[:200].strip() for c in matching_chunks[:2]]

        ent = EntityRecord(
            entity_id=eid,
            canonical_name=item["canonical_name"],
            entity_type=etype,
            description=item["description"],
            aliases=item.get("aliases", []),
            source_doc_ids=doc_ids,
            source_chunk_ids=chunk_ids,
            evidence_excerpts=excerpts,
            is_demo=True,
        )
        entities.append(ent)
        entities_by_norm[normalize_entity_name(ent.canonical_name)] = ent

    db.upsert_entities(entities)

    # Build fixture relationships
    rels: list[RelationshipRecord] = []
    for item in gt["relationships"]:
        src = entities_by_norm.get(normalize_entity_name(item["source"]))
        tgt = entities_by_norm.get(normalize_entity_name(item["target"]))
        if not src or not tgt:
            continue
        rtype = normalize_rel_type(item["type"])
        rid = stable_rel_id(src.entity_id, tgt.entity_id, rtype)
        doc_rec = doc_map_by_name.get(item.get("doc", ""))
        matching_chunks = [
            c for c in all_chunks
            if (src.canonical_name.lower() in c.text.lower() and tgt.canonical_name.lower() in c.text.lower())
        ]
        if not matching_chunks and doc_rec:
            matching_chunks = [c for c in all_chunks if c.doc_id == doc_rec.doc_id][:1]

        doc_ids = list(dict.fromkeys(([doc_rec.doc_id] if doc_rec else []) + [c.doc_id for c in matching_chunks]))
        chunk_ids = [c.chunk_id for c in matching_chunks[:3]]
        excerpts = [c.text[:200].strip() for c in matching_chunks[:2]]

        rels.append(
            RelationshipRecord(
                rel_id=rid,
                source_entity_id=src.entity_id,
                source_name=src.canonical_name,
                target_entity_id=tgt.entity_id,
                target_name=tgt.canonical_name,
                relationship_type=rtype,
                description=item["description"],
                is_inferred=False,
                source_doc_ids=doc_ids,
                source_chunk_ids=chunk_ids,
                evidence_excerpts=excerpts,
                is_demo=True,
            )
        )

    db.upsert_relationships(rels)
    engine.rebuild_from_db()
    engine.compute_metrics_and_persist()
    communities = detect_communities(engine, db)

    # Update document counts
    for doc in doc_map_by_name.values():
        doc.entity_count = sum(1 for e in entities if doc.doc_id in e.source_doc_ids)
        doc.relationship_count = sum(1 for r in rels if doc.doc_id in r.source_doc_ids)
        db.upsert_document(doc)

    return {
        "dataset": gt["dataset_name"],
        "is_synthetic_fixture": True,
        "documents_loaded": len(doc_map_by_name),
        "chunks_created": len(all_chunks),
        "entities_loaded": len(entities),
        "relationships_loaded": len(rels),
        "communities_detected": len(communities),
    }
