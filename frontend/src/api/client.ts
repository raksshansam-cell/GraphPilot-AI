import type {
  CommunityRecord,
  ConsentStatus,
  DocumentRecord,
  EntityRecord,
  EvaluationMetricsReport,
  GraphStats,
  HealthResponse,
  QueryResponse,
  RelationshipRecord,
  ResearchMode,
} from '../types'

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const errText = await res.text()
    throw new Error(errText || `HTTP ${res.status}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  health: () => request<HealthResponse>('/api/health'),
  verifyProviders: () => request<{ providers: Array<Record<string, unknown>> }>('/api/providers/verify'),
  getConsent: () => request<ConsentStatus>('/api/privacy/consent'),
  setConsent: (granted: boolean) => {
    const form = new FormData()
    form.append('granted', String(granted))
    return request<ConsentStatus>('/api/privacy/consent', { method: 'POST', body: form })
  },
  loadDemo: () => request<Record<string, unknown>>('/api/demo/load', { method: 'POST' }),
  listDocuments: () => request<DocumentRecord[]>('/api/documents'),
  uploadDocuments: (files: File[]) => {
    const form = new FormData()
    files.forEach((f) => form.append('files', f))
    return request<{ uploaded: Array<{ document: DocumentRecord; deduplicated: boolean }>; rejected: Array<{ filename: string; reason: string }> }>(
      '/api/documents/upload',
      { method: 'POST', body: form }
    )
  },
  previewDocument: (docId: string) =>
    request<{ document: DocumentRecord; preview: string }>(`/api/documents/${docId}/preview`),
  deleteDocument: (docId: string) =>
    request<Record<string, unknown>>(`/api/documents/${docId}`, { method: 'DELETE' }),
  indexDocuments: (docIds: string[], provider: string, consent: boolean, resume = true, batchSize = 3) =>
    request<{
      status: string
      retryable: boolean
      chunks_created: number
      entities_resolved: number
      relationships_validated: number
      communities_detected: number
      failed_chunks_count: number
      warnings: string[]
      trace: Array<{ node_name: string; status: string; latency_ms: number; details: string }>
    }>('/api/documents/index', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        doc_ids: docIds,
        provider,
        external_ai_consent: consent,
        resume,
        batch_size: batchSize,
      }),
    }),
  graphStats: () => request<GraphStats>('/api/graph/stats'),
  listEntities: (search = '', communityId = '') => {
    const params = new URLSearchParams()
    if (search) params.set('search', search)
    if (communityId) params.set('community_id', communityId)
    return request<EntityRecord[]>(`/api/graph/entities?${params.toString()}`)
  },
  getEntityDetails: (entityId: string) =>
    request<{ entity: EntityRecord; neighbors: EntityRecord[]; relationships: RelationshipRecord[] }>(
      `/api/graph/entities/${entityId}`
    ),
  listRelationships: () => request<RelationshipRecord[]>('/api/graph/relationships'),
  listCommunities: () => request<CommunityRecord[]>('/api/graph/communities'),
  getCommunity: (communityId: string) =>
    request<{ community: CommunityRecord; nodes: EntityRecord[]; edges: RelationshipRecord[] }>(
      `/api/graph/communities/${communityId}`
    ),
  queryGraph: (payload: {
    question: string
    mode: ResearchMode
    provider: string
    top_k: number
    max_hops: number
    external_ai_consent: boolean
  }) =>
    request<QueryResponse>('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getHistory: () => request<Array<Record<string, unknown>>>('/api/history'),
  getLogs: () => request<Array<Record<string, unknown>>>('/api/logs'),
  runEvaluation: (mode: ResearchMode, topK = 6, maxHops = 3) =>
    request<EvaluationMetricsReport>(`/api/evaluation/run?mode=${mode}&top_k=${topK}&max_hops=${maxHops}`, {
      method: 'POST',
    }),
  listEvaluations: () => request<EvaluationMetricsReport[]>('/api/evaluation/results'),
}
