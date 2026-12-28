import { GitCommitHorizontal, Send, Sparkles } from 'lucide-react'
import { useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { api } from '../api/client'
import type { ConsentStatus, QueryResponse, ResearchMode } from '../types'

interface WorkspaceTabProps {
  consent: ConsentStatus | null
  onHighlightNodes: (nodeIds: string[]) => void
  onOpenGraph: () => void
}

const SAMPLE_QUESTIONS = [
  'Trace how Maya Lin connects to the Zero-Trust Access Policy through Project Helios and Telemetry Gateway.',
  'Which technologies does VaultGuard use?',
  'Provide an overall summary of the engineering departments, core products, and security policies at AetherWorks Systems.',
  'What is the annual salary of Maya Lin in 2026?',
]

export function WorkspaceTab({ consent, onHighlightNodes, onOpenGraph }: WorkspaceTabProps) {
  const [question, setQuestion] = useState(SAMPLE_QUESTIONS[0])
  const [mode, setMode] = useState<ResearchMode>('multi_hop')
  const [provider, setProvider] = useState('auto')
  const [topK, setTopK] = useState(6)
  const [maxHops, setMaxHops] = useState(3)
  const [loading, setLoading] = useState(false)
  const [response, setResponse] = useState<QueryResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleAsk = async () => {
    if (!question.trim()) return
    setLoading(true)
    setError(null)
    try {
      const res = await api.queryGraph({
        question,
        mode,
        provider,
        top_k: topK,
        max_hops: maxHops,
        external_ai_consent: consent?.external_ai_consent_granted ?? false,
      })
      setResponse(res)
      const pathNodes = res.graph_paths.flatMap((p) => p.node_ids)
      const entNodes = res.relevant_entities.map((e) => e.entity_id)
      onHighlightNodes(Array.from(new Set([...pathNodes, ...entNodes])))
    } catch (e) {
      setError(String(e))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">GraphRAG Research Workspace</h1>
          <p className="page-desc">
            Ask multi-hop, local entity, global community, or baseline semantic RAG questions with grounded citations.
          </p>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 12 }}>
          <select className="select" value={mode} onChange={(e) => setMode(e.target.value as ResearchMode)}>
            <option value="local">Local Graph Search</option>
            <option value="global">Global Community Search</option>
            <option value="multi_hop">Multi-Hop Graph Search</option>
            <option value="semantic_rag">Baseline Semantic RAG</option>
          </select>

          <select className="select" value={provider} onChange={(e) => setProvider(e.target.value)}>
            <option value="auto">Provider: Auto (Groq → Gemini)</option>
            <option value="groq">Groq (openai/gpt-oss-20b)</option>
            <option value="gemini">Gemini (gemini-3.5-flash-lite)</option>
          </select>

          <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
            Top-K
            <input
              type="number"
              className="input"
              min={1}
              max={20}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              style={{ width: 68 }}
            />
          </label>

          <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
            Max Hops
            <input
              type="number"
              className="input"
              min={1}
              max={4}
              value={maxHops}
              onChange={(e) => setMaxHops(Number(e.target.value))}
              style={{ width: 68 }}
            />
          </label>
        </div>

        <div style={{ display: 'flex', gap: 10 }}>
          <textarea
            className="textarea"
            rows={2}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a complex question across your knowledge graph..."
            style={{ flex: 1 }}
          />
          <button className="btn btn-primary" onClick={() => void handleAsk()} disabled={loading}>
            <Send size={15} />
            {loading ? 'Running...' : 'Research'}
          </button>
        </div>

        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 10 }}>
          {SAMPLE_QUESTIONS.map((sq, idx) => (
            <button key={idx} className="btn" style={{ fontSize: 11.5, padding: '4px 9px' }} onClick={() => setQuestion(sq)}>
              <Sparkles size={12} /> {sq.slice(0, 52)}...
            </button>
          ))}
        </div>
      </div>

      {error && <div className="alert alert-rose">{error}</div>}

      {response && (
        <div className="grid-2">
          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12, flexWrap: 'wrap', gap: 6 }}>
              <div style={{ display: 'flex', gap: 6 }}>
                <span className={`badge ${response.status === 'completed' ? 'badge-green' : response.status === 'insufficient_evidence' ? 'badge-rose' : 'badge-amber'}`}>
                  {response.status}
                </span>
                <span className="badge badge-blue">{response.execution_mode}</span>
                {response.provider_used && <span className="badge">{response.provider_used}</span>}
              </div>
              <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{response.latency_ms} ms</span>
            </div>

            {response.warnings.length > 0 && (
              <div className="alert alert-amber">{response.warnings.join(' | ')}</div>
            )}

            <div className="markdown-body">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{response.answer}</ReactMarkdown>
            </div>

            {response.graph_paths.length > 0 && (
              <div style={{ marginTop: 16 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                  <strong style={{ fontSize: 13 }}><GitCommitHorizontal size={14} /> Graph Paths Used</strong>
                  <button className="btn" style={{ fontSize: 12, padding: '4px 8px' }} onClick={onOpenGraph}>
                    Highlight in Graph
                  </button>
                </div>
                {response.graph_paths.map((p, idx) => (
                  <div key={idx} style={{ background: 'var(--bg-primary)', padding: 8, borderRadius: 6, fontSize: 12.5, marginBottom: 6 }}>
                    {p.description}
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="card">
            <h3 className="card-title">Source Citations ({response.citations.length})</h3>
            {response.citations.length === 0 ? (
              <p className="page-desc">No citations returned.</p>
            ) : (
              response.citations.map((cit, idx) => (
                <div key={idx} style={{ background: 'var(--bg-primary)', padding: 10, borderRadius: 8, marginBottom: 10, border: '1px solid var(--border-color)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, fontWeight: 600, marginBottom: 4, gap: 6 }}>
                    <span>[{idx + 1}] {cit.filename}</span>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <span className={`badge ${cit.used_in_answer ? 'badge-green' : 'badge-blue'}`}>
                        {cit.used_in_answer ? 'Cited in Answer' : 'Retrieved Context'}
                      </span>
                      <span className={`badge ${cit.verified ? 'badge-green' : 'badge-amber'}`}>
                        {cit.verified ? 'Verified' : 'Unverified'}
                      </span>
                    </div>
                  </div>
                  <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginBottom: 4 }}>
                    {cit.page_number ? `Page ${cit.page_number}` : cit.section_title || 'Body'} · <code>{cit.chunk_id}</code>
                  </div>
                  <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>{cit.excerpt}</div>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  )
}
