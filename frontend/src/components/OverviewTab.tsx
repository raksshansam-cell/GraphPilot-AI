import { Database, FileText, Layers, Network, Play, Share2 } from 'lucide-react'
import { useState } from 'react'
import { api } from '../api/client'
import type { DocumentRecord, GraphStats, HealthResponse } from '../types'

interface OverviewTabProps {
  health: HealthResponse | null
  stats: GraphStats | null
  documents: DocumentRecord[]
  onRefresh: () => Promise<void>
}

export function OverviewTab({ health, stats, documents, onRefresh }: OverviewTabProps) {
  const [loadingDemo, setLoadingDemo] = useState(false)
  const [demoMsg, setDemoMsg] = useState<string | null>(null)

  const handleLoadDemo = async () => {
    setLoadingDemo(true)
    setDemoMsg(null)
    try {
      const res = await api.loadDemo()
      setDemoMsg(
        `Loaded synthetic demo: ${res.documents_loaded} documents, ${res.entities_loaded} entities, ${res.relationships_loaded} relationships, ${res.communities_detected} communities.`
      )
      await onRefresh()
    } catch (e) {
      setDemoMsg(`Error loading demo: ${String(e)}`)
    } finally {
      setLoadingDemo(false)
    }
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">System Overview</h1>
          <p className="page-desc">
            Independent Knowledge Graph RAG platform inspired by Microsoft GraphRAG concepts.
          </p>
        </div>
        <button className="btn btn-primary" onClick={handleLoadDemo} disabled={loadingDemo}>
          <Play size={15} />
          {loadingDemo ? 'Loading Demo...' : 'Load Synthetic Demo KB'}
        </button>
      </div>

      {demoMsg && <div className="alert alert-amber">{demoMsg}</div>}

      <div className="grid-4">
        <div className="card">
          <div className="stat-label"><FileText size={14} /> Indexed Documents</div>
          <div className="stat-value">{documents.filter((d) => d.status === 'indexed').length}</div>
          <div className="stat-label">Total uploaded: {documents.length}</div>
        </div>
        <div className="card">
          <div className="stat-label"><Network size={14} /> Entities</div>
          <div className="stat-value">{stats?.node_count ?? 0}</div>
          <div className="stat-label">Components: {stats?.connected_components ?? 0}</div>
        </div>
        <div className="card">
          <div className="stat-label"><Share2 size={14} /> Relationships</div>
          <div className="stat-value">{stats?.edge_count ?? 0}</div>
          <div className="stat-label">Density: {stats?.density ?? 0}</div>
        </div>
        <div className="card">
          <div className="stat-label"><Layers size={14} /> Communities</div>
          <div className="stat-value">{stats?.community_count ?? 0}</div>
          <div className="stat-label">Louvain / Modularity</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2 className="card-title"><Database size={16} /> AI Provider Status</h2>
          {health ? (
            <table className="table">
              <thead>
                <tr>
                  <th>Provider</th>
                  <th>Model</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(health.providers).map(([name, info]) => (
                  <tr key={name}>
                    <td style={{ textTransform: 'capitalize', fontWeight: 600 }}>{name}</td>
                    <td><code>{info.model}</code></td>
                    <td>
                      <span className={`badge ${info.configured ? 'badge-green' : 'badge-amber'}`}>
                        {info.configured ? 'Configured' : 'Not Configured'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="page-desc">Connecting to backend...</p>
          )}
        </div>

        <div className="card">
          <h2 className="card-title"><Network size={16} /> Entity Type Distribution</h2>
          {stats && Object.keys(stats.entity_type_counts).length > 0 ? (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
              {Object.entries(stats.entity_type_counts).map(([type, count]) => (
                <span key={type} className="badge badge-blue" style={{ padding: '6px 10px', fontSize: 12.5 }}>
                  {type}: {count}
                </span>
              ))}
            </div>
          ) : (
            <p className="page-desc">No entities indexed yet. Load the Synthetic Demo KB or upload documents.</p>
          )}
        </div>
      </div>
    </div>
  )
}
