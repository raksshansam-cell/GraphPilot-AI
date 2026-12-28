export type ResearchMode = 'local' | 'global' | 'multi_hop' | 'semantic_rag'

export interface HealthResponse {
  status: string
  version: string
  graph_nodes: number
  graph_edges: number
  providers: Record<string, { configured: boolean; model: string }>
  config: Record<string, unknown>
  consent: ConsentStatus
}

export interface ConsentStatus {
  external_ai_consent_granted: boolean
  granted_at: string | null
  disclosure: string
}

export interface DocumentRecord {
  doc_id: string
  filename: string
  original_filename: string
  file_type: string
  sha256: string
  size_bytes: number
  status: string
  chunk_count: number
  entity_count: number
  relationship_count: number
  error_message: string | null
  is_demo: boolean
  workspace_id: string
  upload_timestamp: string
}

export interface EntityRecord {
  entity_id: string
  canonical_name: string
  entity_type: string
  description: string
  aliases: string[]
  source_doc_ids: string[]
  source_chunk_ids: string[]
  evidence_excerpts: string[]
  is_demo: boolean
  degree_centrality: number
  pagerank: number
  community_id: string | null
}

export interface RelationshipRecord {
  rel_id: string
  source_entity_id: string
  source_name: string
  target_entity_id: string
  target_name: string
  relationship_type: string
  description: string
  is_inferred: boolean
  source_doc_ids: string[]
  source_chunk_ids: string[]
  evidence_excerpts: string[]
  is_demo: boolean
}

export interface CommunityRecord {
  community_id: string
  name: string
  member_entity_ids: string[]
  member_names: string[]
  internal_rel_ids: string[]
  size: number
  key_entities: string[]
  source_doc_ids: string[]
  summary: string | null
  summary_mode: string
  provenance_notes: string
}

export interface GraphStats {
  node_count: number
  edge_count: number
  connected_components: number
  density: number
  entity_type_counts: Record<string, number>
  relationship_type_counts: Record<string, number>
  community_count: number
}

export interface Citation {
  doc_id: string
  filename: string
  chunk_id: string
  page_number: number | null
  section_title: string | null
  excerpt: string
  verified: boolean
  used_in_answer?: boolean
}

export interface GraphPathEvidence {
  node_ids: string[]
  node_names: string[]
  edge_types: string[]
  description: string
}

export interface WorkflowTraceStep {
  node_name: string
  status: string
  latency_ms: number
  details: string
  warning: string | null
}

export interface QueryResponse {
  query_id: string
  question: string
  mode: ResearchMode
  status: string
  execution_mode: string
  provider_used: string | null
  model_used: string | null
  truncated: boolean
  answer: string
  citations: Citation[]
  relevant_entities: EntityRecord[]
  relevant_relationships: RelationshipRecord[]
  graph_paths: GraphPathEvidence[]
  communities_used: CommunityRecord[]
  trace: WorkflowTraceStep[]
  latency_ms: number
  warnings: string[]
  created_at: string
}

export interface EvaluationMetricsReport {
  run_id: string
  dataset_name: string
  mode: ResearchMode
  total_questions: number
  entity_precision: number
  entity_recall: number
  entity_f1: number
  relationship_precision: number
  relationship_recall: number
  relationship_f1: number
  retrieval_recall_at_k: number
  mrr: number
  multi_hop_path_accuracy: number
  citation_validity: number
  abstention_accuracy: number
  avg_latency_ms: number
  per_question: Array<Record<string, unknown>>
  methodology_notes: string
  created_at: string
}
