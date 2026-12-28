"""Strict Pydantic schemas for GraphPilot AI."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EntityType(str, Enum):
    PERSON = "Person"
    ORGANIZATION = "Organization"
    DEPARTMENT = "Department"
    PROJECT = "Project"
    PRODUCT = "Product"
    TECHNOLOGY = "Technology"
    SERVICE = "Service"
    LOCATION = "Location"
    EVENT = "Event"
    POLICY = "Policy"
    CONCEPT = "Concept"


class RelationType(str, Enum):
    WORKS_FOR = "WORKS_FOR"
    MANAGES = "MANAGES"
    OWNS = "OWNS"
    DEVELOPED = "DEVELOPED"
    USES = "USES"
    DEPENDS_ON = "DEPENDS_ON"
    LOCATED_IN = "LOCATED_IN"
    RESPONSIBLE_FOR = "RESPONSIBLE_FOR"
    GOVERNED_BY = "GOVERNED_BY"
    INTEGRATES_WITH = "INTEGRATES_WITH"
    PART_OF = "PART_OF"
    RELATED_TO = "RELATED_TO"
    SUPPORTS = "SUPPORTS"


class ResearchMode(str, Enum):
    LOCAL = "local"
    GLOBAL = "global"
    MULTI_HOP = "multi_hop"
    SEMANTIC_RAG = "semantic_rag"


class WorkflowStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIALLY_COMPLETED = "partially_completed"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    FAILED = "failed"


class ExecutionMode(str, Enum):
    LIVE_LLM = "live_llm"
    SYNTHETIC_DEMO = "synthetic_demo"
    UNAVAILABLE_AI = "unavailable_ai"
    PROVIDER_FALLBACK = "provider_fallback"


# --- Document & Chunk Models ---


class DocumentRecord(BaseModel):
    doc_id: str
    filename: str
    original_filename: str
    file_type: str
    sha256: str
    size_bytes: int
    status: str = "uploaded"  # uploaded, indexing, indexed, failed
    chunk_count: int = 0
    entity_count: int = 0
    relationship_count: int = 0
    error_message: str | None = None
    is_demo: bool = False
    workspace_id: str = "default"
    upload_timestamp: str = Field(default_factory=utc_now_iso)


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    page_number: int | None = None
    section_title: str | None = None
    text: str
    char_start: int = 0
    char_end: int = 0
    embedding: list[float] | None = None


# --- Extraction Schemas (LLM Output Validation) ---


class ExtractedEntityLLM(BaseModel):
    canonical_name: str = Field(..., min_length=1, max_length=200)
    entity_type: EntityType
    description: str = Field(..., min_length=1, max_length=1000)
    aliases: list[str] = Field(default_factory=list)
    evidence_excerpt: str = Field(..., min_length=3, max_length=600)

    @field_validator("canonical_name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        return " ".join(v.strip().split())


class EntityExtractionBatchLLM(BaseModel):
    entities: list[ExtractedEntityLLM] = Field(default_factory=list)


class ExtractedRelationshipLLM(BaseModel):
    source_entity: str = Field(..., min_length=1, max_length=200)
    target_entity: str = Field(..., min_length=1, max_length=200)
    relationship_type: str = Field(..., min_length=2, max_length=64)
    description: str = Field(..., min_length=1, max_length=1000)
    evidence_excerpt: str = Field(..., min_length=3, max_length=600)
    is_inferred: bool = False


class RelationshipExtractionBatchLLM(BaseModel):
    relationships: list[ExtractedRelationshipLLM] = Field(default_factory=list)


# --- Persisted Graph Models ---


class EntityRecord(BaseModel):
    entity_id: str
    canonical_name: str
    entity_type: EntityType
    description: str
    aliases: list[str] = Field(default_factory=list)
    source_doc_ids: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    evidence_excerpts: list[str] = Field(default_factory=list)
    is_demo: bool = False
    degree_centrality: float = 0.0
    pagerank: float = 0.0
    community_id: str | None = None


class RelationshipRecord(BaseModel):
    rel_id: str
    source_entity_id: str
    source_name: str
    target_entity_id: str
    target_name: str
    relationship_type: str
    description: str
    is_inferred: bool = False
    source_doc_ids: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    evidence_excerpts: list[str] = Field(default_factory=list)
    is_demo: bool = False


class CommunityRecord(BaseModel):
    community_id: str
    name: str
    member_entity_ids: list[str] = Field(default_factory=list)
    member_names: list[str] = Field(default_factory=list)
    internal_rel_ids: list[str] = Field(default_factory=list)
    size: int = 0
    key_entities: list[str] = Field(default_factory=list)
    source_doc_ids: list[str] = Field(default_factory=list)
    summary: str | None = None
    summary_mode: str = "deterministic_stats"  # live_llm | deterministic_stats | synthetic_demo
    provenance_notes: str = ""


# --- Query & Grounded Answer Models ---


class Citation(BaseModel):
    doc_id: str
    filename: str
    chunk_id: str
    page_number: int | None = None
    section_title: str | None = None
    excerpt: str
    verified: bool = True
    used_in_answer: bool = False


class GraphPathEvidence(BaseModel):
    node_ids: list[str]
    node_names: list[str]
    edge_types: list[str]
    description: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    mode: ResearchMode = ResearchMode.LOCAL
    provider: str = "auto"  # auto | groq | gemini
    top_k: int = Field(default=6, ge=1, le=25)
    max_hops: int = Field(default=2, ge=1, le=4)
    entity_types: list[EntityType] = Field(default_factory=list)
    relationship_types: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    workspace_id: str = "default"
    external_ai_consent: bool = False


class WorkflowTraceStep(BaseModel):
    node_name: str
    status: WorkflowStatus
    latency_ms: float
    details: str = ""
    warning: str | None = None


class QueryResponse(BaseModel):
    query_id: str
    question: str
    mode: ResearchMode
    status: WorkflowStatus
    execution_mode: ExecutionMode
    provider_used: str | None = None
    model_used: str | None = None
    truncated: bool = False
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    relevant_entities: list[EntityRecord] = Field(default_factory=list)
    relevant_relationships: list[RelationshipRecord] = Field(default_factory=list)
    graph_paths: list[GraphPathEvidence] = Field(default_factory=list)
    communities_used: list[CommunityRecord] = Field(default_factory=list)
    trace: list[WorkflowTraceStep] = Field(default_factory=list)
    latency_ms: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class IndexRequest(BaseModel):
    doc_ids: list[str] = Field(default_factory=list)
    provider: str = "auto"
    external_ai_consent: bool = False
    chunk_size: int = Field(default=900, ge=200, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    resume: bool = True
    batch_size: int = Field(default=3, ge=1, le=10)


class ConsentStatus(BaseModel):
    external_ai_consent_granted: bool = False
    granted_at: str | None = None
    disclosure: str = (
        "When external AI providers (Groq or Gemini) are enabled and used, "
        "relevant document excerpts and entity/relationship context are transmitted "
        "over HTTPS to those third-party APIs for extraction, summarization, and answering."
    )


class EvaluationMetricsReport(BaseModel):
    run_id: str
    dataset_name: str
    mode: ResearchMode
    total_questions: int
    entity_precision: float
    entity_recall: float
    entity_f1: float
    relationship_precision: float
    relationship_recall: float
    relationship_f1: float
    retrieval_recall_at_k: float
    mrr: float
    multi_hop_path_accuracy: float
    citation_validity: float
    abstention_accuracy: float
    avg_latency_ms: float
    per_question: list[dict[str, Any]] = Field(default_factory=list)
    methodology_notes: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
