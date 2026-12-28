"""SQLite persistence layer with parameterized queries and provenance cleanup."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from backend.schemas import (
    ChunkRecord,
    CommunityRecord,
    ConsentStatus,
    DocumentRecord,
    EntityRecord,
    EntityType,
    RelationshipRecord,
    utc_now_iso,
)


class Database:
    """Thread-safe SQLite database manager for GraphPilot AI."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER DEFAULT 0,
                    entity_count INTEGER DEFAULT 0,
                    relationship_count INTEGER DEFAULT 0,
                    error_message TEXT,
                    is_demo INTEGER DEFAULT 0,
                    workspace_id TEXT DEFAULT 'default',
                    upload_timestamp TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);
                CREATE INDEX IF NOT EXISTS idx_documents_workspace ON documents(workspace_id);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    section_title TEXT,
                    text TEXT NOT NULL,
                    char_start INTEGER DEFAULT 0,
                    char_end INTEGER DEFAULT 0,
                    embedding_json TEXT,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

                CREATE TABLE IF NOT EXISTS entities (
                    entity_id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    aliases_json TEXT NOT NULL,
                    source_doc_ids_json TEXT NOT NULL,
                    source_chunk_ids_json TEXT NOT NULL,
                    evidence_excerpts_json TEXT NOT NULL,
                    is_demo INTEGER DEFAULT 0,
                    degree_centrality REAL DEFAULT 0.0,
                    pagerank REAL DEFAULT 0.0,
                    community_id TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(canonical_name);
                CREATE INDEX IF NOT EXISTS idx_entities_type ON entities(entity_type);

                CREATE TABLE IF NOT EXISTS relationships (
                    rel_id TEXT PRIMARY KEY,
                    source_entity_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    target_entity_id TEXT NOT NULL,
                    target_name TEXT NOT NULL,
                    relationship_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    is_inferred INTEGER DEFAULT 0,
                    source_doc_ids_json TEXT NOT NULL,
                    source_chunk_ids_json TEXT NOT NULL,
                    evidence_excerpts_json TEXT NOT NULL,
                    is_demo INTEGER DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_rel_source ON relationships(source_entity_id);
                CREATE INDEX IF NOT EXISTS idx_rel_target ON relationships(target_entity_id);
                CREATE INDEX IF NOT EXISTS idx_rel_type ON relationships(relationship_type);

                CREATE TABLE IF NOT EXISTS communities (
                    community_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    member_entity_ids_json TEXT NOT NULL,
                    member_names_json TEXT NOT NULL,
                    internal_rel_ids_json TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    key_entities_json TEXT NOT NULL,
                    source_doc_ids_json TEXT NOT NULL,
                    summary TEXT,
                    summary_mode TEXT DEFAULT 'deterministic_stats',
                    provenance_notes TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS query_history (
                    query_id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    execution_mode TEXT NOT NULL,
                    provider_used TEXT,
                    model_used TEXT,
                    response_json TEXT NOT NULL,
                    latency_ms REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workflow_logs (
                    log_id TEXT PRIMARY KEY,
                    workflow_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    summary TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluation_results (
                    run_id TEXT PRIMARY KEY,
                    dataset_name TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS consent_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    granted INTEGER NOT NULL DEFAULT 0,
                    granted_at TEXT
                );

                INSERT OR IGNORE INTO consent_state (id, granted, granted_at) VALUES (1, 0, NULL);

                CREATE TABLE IF NOT EXISTS chunk_progress (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    entities_done INTEGER DEFAULT 0,
                    relationships_done INTEGER DEFAULT 0,
                    last_error TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );
                """
            )

    # --- Consent ---

    def get_consent(self) -> ConsentStatus:
        with self.connection() as conn:
            row = conn.execute("SELECT granted, granted_at FROM consent_state WHERE id = 1").fetchone()
            return ConsentStatus(
                external_ai_consent_granted=bool(row["granted"]) if row else False,
                granted_at=row["granted_at"] if row else None,
            )

    def set_consent(self, granted: bool) -> ConsentStatus:
        ts = utc_now_iso() if granted else None
        with self.connection() as conn:
            conn.execute(
                "UPDATE consent_state SET granted = ?, granted_at = ? WHERE id = 1",
                (1 if granted else 0, ts),
            )
        return self.get_consent()

    # --- Documents ---

    def get_document_by_sha256(self, sha256: str, workspace_id: str = "default") -> DocumentRecord | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? AND workspace_id = ?",
                (sha256, workspace_id),
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def upsert_document(self, doc: DocumentRecord) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, original_filename, file_type, sha256, size_bytes,
                    status, chunk_count, entity_count, relationship_count, error_message,
                    is_demo, workspace_id, upload_timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    status = excluded.status,
                    chunk_count = excluded.chunk_count,
                    entity_count = excluded.entity_count,
                    relationship_count = excluded.relationship_count,
                    error_message = excluded.error_message
                """,
                (
                    doc.doc_id,
                    doc.filename,
                    doc.original_filename,
                    doc.file_type,
                    doc.sha256,
                    doc.size_bytes,
                    doc.status,
                    doc.chunk_count,
                    doc.entity_count,
                    doc.relationship_count,
                    doc.error_message,
                    1 if doc.is_demo else 0,
                    doc.workspace_id,
                    doc.upload_timestamp,
                ),
            )

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return self._row_to_doc(row) if row else None

    def list_documents(self, workspace_id: str | None = None) -> list[DocumentRecord]:
        with self.connection() as conn:
            if workspace_id:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE workspace_id = ? ORDER BY upload_timestamp DESC",
                    (workspace_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM documents ORDER BY upload_timestamp DESC").fetchall()
            return [self._row_to_doc(r) for r in rows]

    def delete_document_and_cleanup_provenance(self, doc_id: str) -> dict[str, int]:
        """Delete a document, its chunks, and prune graph entities/relationships lacking remaining sources."""
        removed_entities = 0
        removed_rels = 0
        with self.connection() as conn:
            # 1. Remove doc (cascades to chunks)
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

            # 2. Clean relationships provenance
            rel_rows = conn.execute("SELECT * FROM relationships").fetchall()
            for r in rel_rows:
                doc_ids = json.loads(r["source_doc_ids_json"])
                if doc_id in doc_ids:
                    new_docs = [d for d in doc_ids if d != doc_id]
                    if not new_docs:
                        conn.execute("DELETE FROM relationships WHERE rel_id = ?", (r["rel_id"],))
                        removed_rels += 1
                    else:
                        conn.execute(
                            "UPDATE relationships SET source_doc_ids_json = ? WHERE rel_id = ?",
                            (json.dumps(new_docs), r["rel_id"]),
                        )

            # 3. Clean entities provenance
            ent_rows = conn.execute("SELECT * FROM entities").fetchall()
            removed_entity_ids: set[str] = set()
            for e in ent_rows:
                doc_ids = json.loads(e["source_doc_ids_json"])
                if doc_id in doc_ids:
                    new_docs = [d for d in doc_ids if d != doc_id]
                    if not new_docs:
                        conn.execute("DELETE FROM entities WHERE entity_id = ?", (e["entity_id"],))
                        removed_entity_ids.add(e["entity_id"])
                        removed_entities += 1
                    else:
                        conn.execute(
                            "UPDATE entities SET source_doc_ids_json = ? WHERE entity_id = ?",
                            (json.dumps(new_docs), e["entity_id"]),
                        )

            # 4. Remove dangling relationships referencing deleted entities
            if removed_entity_ids:
                all_rels = conn.execute("SELECT rel_id, source_entity_id, target_entity_id FROM relationships").fetchall()
                for r in all_rels:
                    if r["source_entity_id"] in removed_entity_ids or r["target_entity_id"] in removed_entity_ids:
                        conn.execute("DELETE FROM relationships WHERE rel_id = ?", (r["rel_id"],))
                        removed_rels += 1

        return {"removed_entities": removed_entities, "removed_relationships": removed_rels}

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            filename=row["filename"],
            original_filename=row["original_filename"],
            file_type=row["file_type"],
            sha256=row["sha256"],
            size_bytes=row["size_bytes"],
            status=row["status"],
            chunk_count=row["chunk_count"],
            entity_count=row["entity_count"],
            relationship_count=row["relationship_count"],
            error_message=row["error_message"],
            is_demo=bool(row["is_demo"]),
            workspace_id=row["workspace_id"],
            upload_timestamp=row["upload_timestamp"],
        )

    # --- Chunks ---

    def replace_chunks_for_doc(self, doc_id: str, chunks: list[ChunkRecord]) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, filename, chunk_index, page_number,
                    section_title, text, char_start, char_end, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.filename,
                        c.chunk_index,
                        c.page_number,
                        c.section_title,
                        c.text,
                        c.char_start,
                        c.char_end,
                        json.dumps(c.embedding) if c.embedding is not None else None,
                    )
                    for c in chunks
                ],
            )

    def get_chunks(self, doc_ids: list[str] | None = None, workspace_id: str | None = None) -> list[ChunkRecord]:
        with self.connection() as conn:
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                rows = conn.execute(
                    f"SELECT * FROM chunks WHERE doc_id IN ({placeholders}) ORDER BY doc_id, chunk_index",
                    tuple(doc_ids),
                ).fetchall()
            elif workspace_id:
                rows = conn.execute(
                    """
                    SELECT c.* FROM chunks c
                    JOIN documents d ON c.doc_id = d.doc_id
                    WHERE d.workspace_id = ?
                    ORDER BY c.doc_id, c.chunk_index
                    """,
                    (workspace_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM chunks ORDER BY doc_id, chunk_index").fetchall()
            return [self._row_to_chunk(r) for r in rows]

    def get_chunk_by_id(self, chunk_id: str) -> ChunkRecord | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
            return self._row_to_chunk(row) if row else None

    # --- Chunk Indexing Progress (for resume) ---

    def get_chunk_progress_map(self, doc_ids: list[str] | None = None) -> dict[str, dict[str, Any]]:
        with self.connection() as conn:
            if doc_ids:
                placeholders = ",".join("?" for _ in doc_ids)
                rows = conn.execute(
                    f"SELECT * FROM chunk_progress WHERE doc_id IN ({placeholders})",
                    tuple(doc_ids),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM chunk_progress").fetchall()
            return {
                r["chunk_id"]: {
                    "doc_id": r["doc_id"],
                    "entities_done": bool(r["entities_done"]),
                    "relationships_done": bool(r["relationships_done"]),
                    "last_error": r["last_error"],
                }
                for r in rows
            }

    def mark_chunk_progress(
        self,
        chunk_id: str,
        doc_id: str,
        entities_done: bool | None = None,
        relationships_done: bool | None = None,
        last_error: str | None = None,
    ) -> None:
        with self.connection() as conn:
            existing = conn.execute(
                "SELECT entities_done, relationships_done FROM chunk_progress WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
            e_done = (1 if entities_done else 0) if entities_done is not None else (existing["entities_done"] if existing else 0)
            r_done = (1 if relationships_done else 0) if relationships_done is not None else (existing["relationships_done"] if existing else 0)
            conn.execute(
                """
                INSERT INTO chunk_progress (chunk_id, doc_id, entities_done, relationships_done, last_error, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    entities_done = excluded.entities_done,
                    relationships_done = excluded.relationships_done,
                    last_error = excluded.last_error,
                    updated_at = excluded.updated_at
                """,
                (chunk_id, doc_id, e_done, r_done, last_error, utc_now_iso()),
            )

    def reset_chunk_progress(self, doc_id: str) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM chunk_progress WHERE doc_id = ?", (doc_id,))

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            filename=row["filename"],
            chunk_index=row["chunk_index"],
            page_number=row["page_number"],
            section_title=row["section_title"],
            text=row["text"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            embedding=json.loads(row["embedding_json"]) if row["embedding_json"] else None,
        )

    # --- Entities ---

    def upsert_entities(self, entities: list[EntityRecord]) -> None:
        with self.connection() as conn:
            conn.executemany(
                """
                INSERT INTO entities (
                    entity_id, canonical_name, entity_type, description,
                    aliases_json, source_doc_ids_json, source_chunk_ids_json,
                    evidence_excerpts_json, is_demo, degree_centrality, pagerank, community_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    canonical_name = excluded.canonical_name,
                    entity_type = excluded.entity_type,
                    description = excluded.description,
                    aliases_json = excluded.aliases_json,
                    source_doc_ids_json = excluded.source_doc_ids_json,
                    source_chunk_ids_json = excluded.source_chunk_ids_json,
                    evidence_excerpts_json = excluded.evidence_excerpts_json,
                    is_demo = excluded.is_demo,
                    degree_centrality = excluded.degree_centrality,
                    pagerank = excluded.pagerank,
                    community_id = excluded.community_id
                """,
                [
                    (
                        e.entity_id,
                        e.canonical_name,
                        e.entity_type.value,
                        e.description,
                        json.dumps(e.aliases),
                        json.dumps(e.source_doc_ids),
                        json.dumps(e.source_chunk_ids),
                        json.dumps(e.evidence_excerpts),
                        1 if e.is_demo else 0,
                        e.degree_centrality,
                        e.pagerank,
                        e.community_id,
                    )
                    for e in entities
                ],
            )

    def list_entities(self) -> list[EntityRecord]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM entities ORDER BY pagerank DESC, canonical_name ASC").fetchall()
            return [self._row_to_entity(r) for r in rows]

    def get_entity(self, entity_id: str) -> EntityRecord | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM entities WHERE entity_id = ?", (entity_id,)).fetchone()
            return self._row_to_entity(row) if row else None

    @staticmethod
    def _row_to_entity(row: sqlite3.Row) -> EntityRecord:
        return EntityRecord(
            entity_id=row["entity_id"],
            canonical_name=row["canonical_name"],
            entity_type=EntityType(row["entity_type"]),
            description=row["description"],
            aliases=json.loads(row["aliases_json"]),
            source_doc_ids=json.loads(row["source_doc_ids_json"]),
            source_chunk_ids=json.loads(row["source_chunk_ids_json"]),
            evidence_excerpts=json.loads(row["evidence_excerpts_json"]),
            is_demo=bool(row["is_demo"]),
            degree_centrality=row["degree_centrality"],
            pagerank=row["pagerank"],
            community_id=row["community_id"],
        )

    # --- Relationships ---

    def upsert_relationships(self, rels: list[RelationshipRecord]) -> None:
        with self.connection() as conn:
            conn.executemany(
                """
                INSERT INTO relationships (
                    rel_id, source_entity_id, source_name, target_entity_id, target_name,
                    relationship_type, description, is_inferred, source_doc_ids_json,
                    source_chunk_ids_json, evidence_excerpts_json, is_demo
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rel_id) DO UPDATE SET
                    description = excluded.description,
                    source_doc_ids_json = excluded.source_doc_ids_json,
                    source_chunk_ids_json = excluded.source_chunk_ids_json,
                    evidence_excerpts_json = excluded.evidence_excerpts_json,
                    is_inferred = excluded.is_inferred,
                    is_demo = excluded.is_demo
                """,
                [
                    (
                        r.rel_id,
                        r.source_entity_id,
                        r.source_name,
                        r.target_entity_id,
                        r.target_name,
                        r.relationship_type,
                        r.description,
                        1 if r.is_inferred else 0,
                        json.dumps(r.source_doc_ids),
                        json.dumps(r.source_chunk_ids),
                        json.dumps(r.evidence_excerpts),
                        1 if r.is_demo else 0,
                    )
                    for r in rels
                ],
            )

    def list_relationships(self) -> list[RelationshipRecord]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM relationships").fetchall()
            return [self._row_to_rel(r) for r in rows]

    @staticmethod
    def _row_to_rel(row: sqlite3.Row) -> RelationshipRecord:
        return RelationshipRecord(
            rel_id=row["rel_id"],
            source_entity_id=row["source_entity_id"],
            source_name=row["source_name"],
            target_entity_id=row["target_entity_id"],
            target_name=row["target_name"],
            relationship_type=row["relationship_type"],
            description=row["description"],
            is_inferred=bool(row["is_inferred"]),
            source_doc_ids=json.loads(row["source_doc_ids_json"]),
            source_chunk_ids=json.loads(row["source_chunk_ids_json"]),
            evidence_excerpts=json.loads(row["evidence_excerpts_json"]),
            is_demo=bool(row["is_demo"]),
        )

    # --- Communities ---

    def replace_communities(self, communities: list[CommunityRecord]) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM communities")
            conn.executemany(
                """
                INSERT INTO communities (
                    community_id, name, member_entity_ids_json, member_names_json,
                    internal_rel_ids_json, size, key_entities_json, source_doc_ids_json,
                    summary, summary_mode, provenance_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.community_id,
                        c.name,
                        json.dumps(c.member_entity_ids),
                        json.dumps(c.member_names),
                        json.dumps(c.internal_rel_ids),
                        c.size,
                        json.dumps(c.key_entities),
                        json.dumps(c.source_doc_ids),
                        c.summary,
                        c.summary_mode,
                        c.provenance_notes,
                    )
                    for c in communities
                ],
            )

    def list_communities(self) -> list[CommunityRecord]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM communities ORDER BY size DESC").fetchall()
            return [self._row_to_comm(r) for r in rows]

    def get_community(self, community_id: str) -> CommunityRecord | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM communities WHERE community_id = ?", (community_id,)).fetchone()
            return self._row_to_comm(row) if row else None

    @staticmethod
    def _row_to_comm(row: sqlite3.Row) -> CommunityRecord:
        return CommunityRecord(
            community_id=row["community_id"],
            name=row["name"],
            member_entity_ids=json.loads(row["member_entity_ids_json"]),
            member_names=json.loads(row["member_names_json"]),
            internal_rel_ids=json.loads(row["internal_rel_ids_json"]),
            size=row["size"],
            key_entities=json.loads(row["key_entities_json"]),
            source_doc_ids=json.loads(row["source_doc_ids_json"]),
            summary=row["summary"],
            summary_mode=row["summary_mode"],
            provenance_notes=row["provenance_notes"],
        )

    # --- Query History, Workflow Logs, Evaluations ---

    def save_query_history(self, query_id: str, question: str, mode: str, status: str, execution_mode: str,
                           provider_used: str | None, model_used: str | None, response_json: str,
                           latency_ms: float, created_at: str) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO query_history (
                    query_id, question, mode, status, execution_mode,
                    provider_used, model_used, response_json, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (query_id, question, mode, status, execution_mode, provider_used, model_used, response_json, latency_ms, created_at),
            )

    def list_query_history(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM query_history ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                {
                    "query_id": r["query_id"],
                    "question": r["question"],
                    "mode": r["mode"],
                    "status": r["status"],
                    "execution_mode": r["execution_mode"],
                    "provider_used": r["provider_used"],
                    "model_used": r["model_used"],
                    "response": json.loads(r["response_json"]),
                    "latency_ms": r["latency_ms"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def save_workflow_log(self, log_id: str, workflow_type: str, status: str, trace: list[dict[str, Any]], summary: str = "") -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO workflow_logs (log_id, workflow_type, status, trace_json, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (log_id, workflow_type, status, json.dumps(trace), summary, utc_now_iso()),
            )

    def list_workflow_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM workflow_logs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                {
                    "log_id": r["log_id"],
                    "workflow_type": r["workflow_type"],
                    "status": r["status"],
                    "trace": json.loads(r["trace_json"]),
                    "summary": r["summary"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def save_evaluation_result(self, run_id: str, dataset_name: str, mode: str, report_json: str, created_at: str) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_results (run_id, dataset_name, mode, report_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, dataset_name, mode, report_json, created_at),
            )

    def list_evaluation_results(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_results ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [json.loads(r["report_json"]) for r in rows]

    def clear_all_graph_data(self) -> None:
        """Reset all documents, chunks, entities, relationships, communities (used when loading fresh demo or resetting)."""
        with self.connection() as conn:
            conn.executescript(
                """
                DELETE FROM communities;
                DELETE FROM relationships;
                DELETE FROM entities;
                DELETE FROM chunks;
                DELETE FROM documents;
                """
            )
