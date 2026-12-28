import { BarChart3, Play } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { EvaluationMetricsReport, ResearchMode } from '../types'

export function EvaluationTab() {
  const [mode, setMode] = useState<ResearchMode>('multi_hop')
  const [running, setRunning] = useState(false)
  const [reports, setReports] = useState<EvaluationMetricsReport[]>([])

  const loadResults = async () => {
    const res = await api.listEvaluations()
    setReports(res)
  }

  useEffect(() => {
    void loadResults()
  }, [])

  const handleRun = async () => {
    setRunning(true)
    try {
      await api.runEvaluation(mode)
      await loadResults()
    } finally {
      setRunning(false)
    }
  }

  const latest = reports[0]

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">GraphRAG Evaluation</h1>
          <p className="page-desc">
            16-question benchmark comparing GraphRAG modes against Baseline Semantic RAG on the AetherWorks dataset.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <select className="select" value={mode} onChange={(e) => setMode(e.target.value as ResearchMode)}>
            <option value="multi_hop">Multi-Hop Graph Search</option>
            <option value="local">Local Graph Search</option>
            <option value="global">Global Community Search</option>
            <option value="semantic_rag">Baseline Semantic RAG</option>
          </select>
          <button className="btn btn-primary" onClick={() => void handleRun()} disabled={running}>
            <Play size={14} /> {running ? 'Evaluating...' : 'Run Benchmark'}
          </button>
        </div>
      </div>

      {latest && (
        <div className="grid-4">
          <div className="card">
            <div className="stat-label">Entity F1 / Rel F1</div>
            <div className="stat-value">{latest.entity_f1} / {latest.relationship_f1}</div>
            <div className="stat-label">P={latest.entity_precision}, R={latest.entity_recall}</div>
          </div>
          <div className="card">
            <div className="stat-label">Retrieval Recall@K</div>
            <div className="stat-value">{(latest.retrieval_recall_at_k * 100).toFixed(1)}%</div>
            <div className="stat-label">MRR: {latest.mrr}</div>
          </div>
          <div className="card">
            <div className="stat-label">Multi-Hop Path Acc</div>
            <div className="stat-value">{(latest.multi_hop_path_accuracy * 100).toFixed(1)}%</div>
            <div className="stat-label">Citation Validity: {(latest.citation_validity * 100).toFixed(1)}%</div>
          </div>
          <div className="card">
            <div className="stat-label">Abstention Acc / Latency</div>
            <div className="stat-value">{(latest.abstention_accuracy * 100).toFixed(1)}%</div>
            <div className="stat-label">Avg Latency: {latest.avg_latency_ms} ms</div>
          </div>
        </div>
      )}

      <div className="card">
        <h3 className="card-title"><BarChart3 size={15} /> Benchmark Runs</h3>
        <table className="table">
          <thead>
            <tr>
              <th>Mode</th>
              <th>Recall@K</th>
              <th>MRR</th>
              <th>Multi-Hop</th>
              <th>Citations</th>
              <th>Abstention</th>
              <th>Avg Latency</th>
            </tr>
          </thead>
          <tbody>
            {reports.map((r) => (
              <tr key={r.run_id}>
                <td><span className="badge badge-blue">{r.mode}</span></td>
                <td>{(r.retrieval_recall_at_k * 100).toFixed(1)}%</td>
                <td>{r.mrr}</td>
                <td>{(r.multi_hop_path_accuracy * 100).toFixed(1)}%</td>
                <td>{(r.citation_validity * 100).toFixed(1)}%</td>
                <td>{(r.abstention_accuracy * 100).toFixed(1)}%</td>
                <td>{r.avg_latency_ms} ms</td>
              </tr>
            ))}
            {reports.length === 0 && (
              <tr>
                <td colSpan={7} style={{ textAlign: 'center', color: 'var(--text-secondary)' }}>
                  Click "Run Benchmark" to evaluate retrieval and reasoning metrics.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}
