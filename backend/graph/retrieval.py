"""GraphRAG retrieval strategies: Local, Global, Multi-Hop, and Baseline Semantic RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.database import Database
from backend.graph.engine import KnowledgeGraphEngine
from backend.ingestion.embeddings import LocalEmbeddingService
from backend.schemas import (
    ChunkRecord,
    CommunityRecord,
    EntityRecord,
    EntityType,
    GraphPathEvidence,
    RelationshipRecord,
)


@dataclass
class RetrievalBundle:
    entities: list[EntityRecord] = field(default_factory=list)
    relationships: list[RelationshipRecord] = field(default_factory=list)
    communities: list[CommunityRecord] = field(default_factory=list)
    graph_paths: list[GraphPathEvidence] = field(default_factory=list)
    chunks: list[ChunkRecord] = field(default_factory=list)


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", text.lower()) if len(t) >= 2}


_GENERIC_ENTITY_NOUNS = {
    "project", "service", "services", "system", "systems", "policy", "policies",
    "department", "departments", "team", "company", "organization", "technology",
    "technologies", "platform", "engine", "report", "overview", "data", "cloud",
    "security", "access", "management", "infrastructure", "architecture",
}


def match_entities_to_query(
    question: str,
    engine: KnowledgeGraphEngine,
    top_k: int = 6,
    entity_types: list[EntityType] | None = None,
    doc_ids: list[str] | None = None,
) -> list[EntityRecord]:
    """Match question terms against entity canonical names, aliases, and specific descriptions."""
    q_lower = question.lower()
    q_tokens = _tokenize(question)
    specific_q_tokens = q_tokens - _GENERIC_ENTITY_NOUNS
    doc_set = set(doc_ids) if doc_ids else None
    scored: list[tuple[float, EntityRecord]] = []

    for ent in engine.entities_by_id.values():
        if entity_types and ent.entity_type not in entity_types:
            continue
        if doc_set and not (set(ent.source_doc_ids) & doc_set):
            continue

        score = 0.0
        name_l = ent.canonical_name.lower()
        exact_hit = name_l in q_lower
        if exact_hit:
            score += 8.0
        for al in ent.aliases:
            if al.lower() in q_lower:
                exact_hit = True
                score += 6.0

        name_tokens = _tokenize(f"{ent.canonical_name} {' '.join(ent.aliases)}") - _GENERIC_ENTITY_NOUNS
        name_overlap = len(specific_q_tokens & name_tokens)
        if name_overlap > 0:
            score += name_overlap * 3.0

        desc_tokens = _tokenize(ent.description) - _GENERIC_ENTITY_NOUNS
        desc_overlap = len(specific_q_tokens & desc_tokens)
        if desc_overlap >= 2 or (exact_hit and desc_overlap >= 1):
            score += desc_overlap * 0.6

        if score > 0:
            score += ent.pagerank * 1.5
            scored.append((score, ent))

    scored.sort(key=lambda x: (-x[0], -x[1].pagerank))
    if not scored:
        return []

    # Prune low-relevance noise when strong entity matches exist
    top_score = scored[0][0]
    if top_score >= 8.0:
        filtered = [(s, e) for s, e in scored if s >= 2.5]
        if filtered:
            scored = filtered

    return [e for _, e in scored[:top_k]]


def retrieve_semantic_chunks(
    question: str,
    db: Database,
    embedder: LocalEmbeddingService,
    top_k: int = 6,
    doc_ids: list[str] | None = None,
    workspace_id: str = "default",
) -> list[ChunkRecord]:
    """Baseline semantic retrieval over local chunk embeddings + lexical tie-breaker."""
    chunks = db.get_chunks(doc_ids=doc_ids or None, workspace_id=workspace_id)
    if not chunks:
        return []

    q_vec = embedder.embed_query(question)
    q_tokens = _tokenize(question)

    # Ensure chunks have embeddings
    missing = [c for c in chunks if not c.embedding]
    if missing:
        vecs = embedder.embed_texts([c.text for c in missing])
        for c, v in zip(missing, vecs):
            c.embedding = v

    scored: list[tuple[float, ChunkRecord]] = []
    for c in chunks:
        cos = embedder.cosine_similarity(q_vec, c.embedding or [])
        c_tokens = _tokenize(c.text)
        lex = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        combined = cos * 0.75 + lex * 0.25
        scored.append((combined, c))

    scored.sort(key=lambda x: -x[0])
    # Filter out completely irrelevant chunks when similarity is near zero
    top = [c for s, c in scored[:top_k] if s > 0.08]
    return top


def _collect_chunks_for_evidence(
    entities: list[EntityRecord],
    rels: list[RelationshipRecord],
    db: Database,
    doc_ids: list[str] | None = None,
    limit: int = 10,
) -> list[ChunkRecord]:
    chunk_ids: list[str] = []
    seen: set[str] = set()
    doc_set = set(doc_ids) if doc_ids else None

    for rel in rels:
        for cid in rel.source_chunk_ids:
            if cid not in seen:
                seen.add(cid)
                chunk_ids.append(cid)
    for ent in entities:
        for cid in ent.source_chunk_ids:
            if cid not in seen:
                seen.add(cid)
                chunk_ids.append(cid)

    chunks: list[ChunkRecord] = []
    for cid in chunk_ids:
        c = db.get_chunk_by_id(cid)
        if c and (not doc_set or c.doc_id in doc_set):
            chunks.append(c)
        if len(chunks) >= limit:
            break
    return chunks


def retrieve_local(
    question: str,
    engine: KnowledgeGraphEngine,
    db: Database,
    embedder: LocalEmbeddingService,
    top_k: int = 6,
    entity_types: list[EntityType] | None = None,
    relationship_types: list[str] | None = None,
    doc_ids: list[str] | None = None,
    workspace_id: str = "default",
) -> RetrievalBundle:
    """Local Graph Search: match entities, expand 1-hop neighbors, gather supporting chunks."""
    seeds = match_entities_to_query(question, engine, top_k=top_k, entity_types=entity_types, doc_ids=doc_ids)
    all_entities: dict[str, EntityRecord] = {e.entity_id: e for e in seeds}
    all_rels: dict[str, RelationshipRecord] = {}

    for seed in seeds:
        nbrs, rels = engine.get_neighbors(
            seed.entity_id, max_hops=1, relationship_types=relationship_types, doc_ids=doc_ids
        )
        for n in nbrs:
            all_entities[n.entity_id] = n
        for r in rels:
            all_rels[r.rel_id] = r

    chunks = _collect_chunks_for_evidence(
        list(all_entities.values()), list(all_rels.values()), db, doc_ids=doc_ids, limit=top_k + 2
    )
    if not chunks:
        chunks = retrieve_semantic_chunks(question, db, embedder, top_k=top_k, doc_ids=doc_ids, workspace_id=workspace_id)

    return RetrievalBundle(
        entities=list(all_entities.values())[: top_k * 2],
        relationships=list(all_rels.values())[: top_k * 3],
        chunks=chunks,
    )


def retrieve_global(
    question: str,
    engine: KnowledgeGraphEngine,
    db: Database,
    embedder: LocalEmbeddingService,
    top_k: int = 5,
    doc_ids: list[str] | None = None,
    workspace_id: str = "default",
) -> RetrievalBundle:
    """Global Community Search: rank communities by relevance and aggregate community evidence."""
    communities = db.list_communities()
    q_tokens = _tokenize(question)
    doc_set = set(doc_ids) if doc_ids else None

    scored: list[tuple[float, CommunityRecord]] = []
    for comm in communities:
        if doc_set and not (set(comm.source_doc_ids) & doc_set):
            continue
        text = f"{comm.name} {' '.join(comm.member_names)} {comm.summary or ''}"
        c_tokens = _tokenize(text)
        overlap = len(q_tokens & c_tokens)
        score = overlap + (0.2 if comm.size > 1 else 0.0)
        scored.append((score, comm))

    scored.sort(key=lambda x: (-x[0], -x[1].size))
    selected_comms = [c for s, c in scored[:top_k] if s > 0]
    if not selected_comms and communities:
        # For broad global questions ("summarize key themes"), include top communities
        if any(w in question.lower() for w in ("overall", "summary", "themes", "architecture", "organization", "all", "overview")):
            selected_comms = [c for _, c in scored[:top_k]]

    entities: dict[str, EntityRecord] = {}
    rels: dict[str, RelationshipRecord] = {}
    for comm in selected_comms:
        for eid in comm.member_entity_ids[:8]:
            if eid in engine.entities_by_id:
                entities[eid] = engine.entities_by_id[eid]
        for rid in comm.internal_rel_ids[:12]:
            if rid in engine.rels_by_id:
                rels[rid] = engine.rels_by_id[rid]

    chunks = _collect_chunks_for_evidence(list(entities.values()), list(rels.values()), db, doc_ids=doc_ids, limit=top_k + 3)
    return RetrievalBundle(
        entities=list(entities.values()),
        relationships=list(rels.values()),
        communities=selected_comms,
        chunks=chunks,
    )


def retrieve_multi_hop(
    question: str,
    engine: KnowledgeGraphEngine,
    db: Database,
    embedder: LocalEmbeddingService,
    top_k: int = 6,
    max_hops: int = 2,
    entity_types: list[EntityType] | None = None,
    relationship_types: list[str] | None = None,
    doc_ids: list[str] | None = None,
    workspace_id: str = "default",
) -> RetrievalBundle:
    """Multi-Hop Graph Search: connect matched entities via bounded traversal and return path evidence."""
    seeds = match_entities_to_query(question, engine, top_k=top_k, entity_types=entity_types, doc_ids=doc_ids)
    seed_ids = [s.entity_id for s in seeds]
    raw_paths = engine.bounded_multi_hop_paths(seed_ids, max_hops=max_hops, max_paths=top_k * 3, doc_ids=doc_ids)

    # Prioritize paths by seed coverage, query token relevance, and compactness
    q_tokens = _tokenize(question) - _GENERIC_ENTITY_NOUNS
    seed_set = set(seed_ids)

    def _path_score(p: GraphPathEvidence) -> tuple[float, int]:
        seed_hits = sum(1 for nid in p.node_ids if nid in seed_set)
        p_tokens = _tokenize(p.description)
        q_hits = len(q_tokens & p_tokens)
        # Prefer paths connecting >=2 matched seeds and shorter hop count
        score = seed_hits * 3.0 + q_hits * 1.0 - (len(p.edge_types) * 0.15)
        return (score, -len(p.edge_types))

    raw_paths.sort(key=_path_score, reverse=True)
    paths = raw_paths[: top_k * 2]

    entities: dict[str, EntityRecord] = {e.entity_id: e for e in seeds}
    rels: dict[str, RelationshipRecord] = {}

    for p in paths:
        for nid in p.node_ids:
            if nid in engine.entities_by_id:
                entities[nid] = engine.entities_by_id[nid]
        for i in range(len(p.node_ids) - 1):
            u, v = p.node_ids[i], p.node_ids[i + 1]
            for r in engine.rels_by_id.values():
                if (r.source_entity_id == u and r.target_entity_id == v) or (
                    r.source_entity_id == v and r.target_entity_id == u
                ):
                    if not relationship_types or r.relationship_type in relationship_types:
                        rels[r.rel_id] = r

    # Also expand 1-hop from top 2 seeds if paths were sparse
    if len(paths) < 2:
        for sid in seed_ids[:2]:
            nbrs, nrels = engine.get_neighbors(sid, max_hops=min(max_hops, 2), relationship_types=relationship_types, doc_ids=doc_ids)
            for n in nbrs:
                entities[n.entity_id] = n
            for r in nrels:
                rels[r.rel_id] = r

    chunks = _collect_chunks_for_evidence(list(entities.values()), list(rels.values()), db, doc_ids=doc_ids, limit=top_k + 4)
    if not chunks:
        chunks = retrieve_semantic_chunks(question, db, embedder, top_k=top_k, doc_ids=doc_ids, workspace_id=workspace_id)
    return RetrievalBundle(
        entities=list(entities.values()),
        relationships=list(rels.values()),
        graph_paths=paths,
        chunks=chunks,
    )
