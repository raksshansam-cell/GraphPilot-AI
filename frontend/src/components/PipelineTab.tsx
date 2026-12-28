import { GitBranch, RefreshCw } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../api/client'

const INDEXING_NODES = [
  '1. Document Analyzer',
  '2. Text Chunker',
  '3. Entity Extraction Agent',
  '4. Relationship Extraction Agent',
  '5. Evidence Validator',
  '6. Entity Resolution Agent',
  '7. Knowledge Graph Builder',
  '8. Community Detection',
  '9. Community Summary Agent',
]

const QUERY_NODES = [
  '1. Supervisor',
  '2. Query Analyzer',
  '3. Entity Matcher',
  '4. Graph / Community / Multi-Hop Retriever',
  '5. Evidence Validator',
  '6. Answer Generation Agent',
  '7. Citation Validator',
]

export function PipelineTab() {
  const [logs, setLogs] = useState<Array<Record<string, unknown>>>([])

  const loadLogs = async () => {
    const res = await api.getLogs()
    setLogs(res)
  }

  useEffect(() => {
    void loadLogs()
  }, [])

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">LangGraph Pipeline & Traces</h1>
          <p className="page-desc">
            Inspect the 9-node Indexing and Query StateGraph topologies and real node-level execution latencies.
          </p>
        </div>
        <button className="btn" onClick={() => void loadLogs()}>
          <RefreshCw size={14} /> Refresh Logs
        </button>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title"><GitBranch size={15} /> Indexing StateGraph</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            {INDEXING_NODES.map((n) => (
              <div key={n} style={{ padding: '7px 10px', background: 'var(--bg-primary)', borderRadius: 6, fontSize: 13 }}>
                {n}
              </div>
            ))}
          </div>
        </div>
        <div className="card">
          <h3 className="card-title"><GitBranch size={15} /> Query StateGraph (Conditional Routing)</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            {QUERY_NODES.map((n) => (
              <div key={n} style={{ padding: '7px 10px', background: 'var(--bg-primary)', borderRadius: 6, fontSize: 13 }}>
                {n}
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="card">
        <h3 className="card-title">Recent Execution Traces</h3>
        {logs.map((log, i) => {
          const trace = (log.trace as Array<Record<string, unknown>>) || []
          return (
            <div key={i} style={{ padding: 12, background: 'var(--bg-primary)', borderRadius: 8, marginBottom: 10, border: '1px solid var(--border-color)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                <div>
                  <span className="badge badge-blue">{String(log.workflow_type)}</span>{' '}
                  <span className="badge badge-green">{String(log.status)}</span>{' '}
                  <strong style={{ fontSize: 13 }}>{String(log.summary || '')}</strong>
                </div>
                <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{String(log.created_at)}</span>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {trace.map((step, j) => (
                  <span key={j} className="badge" style={{ fontSize: 11.5 }}>
                    {String(step.node_name)}: {String(step.latency_ms)} ms
                  </span>
                ))}
              </div>
            </div>
          )
        })}
        {logs.length === 0 && <p className="page-desc">No workflow runs recorded yet.</p>}
      </div>
    </div>
  )
}
