import { Layers } from 'lucide-react'
import { useState } from 'react'
import { api } from '../api/client'
import type { CommunityRecord, EntityRecord, RelationshipRecord } from '../types'

interface CommunitiesTabProps {
  communities: CommunityRecord[]
}

export function CommunitiesTab({ communities }: CommunitiesTabProps) {
  const [selected, setSelected] = useState<{
    community: CommunityRecord
    nodes: EntityRecord[]
    edges: RelationshipRecord[]
  } | null>(null)

  const handleInspect = async (cid: string) => {
    const res = await api.getCommunity(cid)
    setSelected(res)
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Community Explorer</h1>
          <p className="page-desc">
            Louvain / modularity graph communities with member entities, internal relationships, and provenance.
          </p>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title"><Layers size={15} /> Detected Communities ({communities.length})</h3>
          {communities.map((c) => (
            <div
              key={c.community_id}
              onClick={() => void handleInspect(c.community_id)}
              style={{
                padding: 12,
                borderRadius: 8,
                background: selected?.community.community_id === c.community_id ? 'var(--bg-hover)' : 'var(--bg-primary)',
                border: '1px solid var(--border-color)',
                marginBottom: 10,
                cursor: 'pointer',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                <strong>{c.name}</strong>
                <span className="badge badge-blue">{c.size} entities</span>
              </div>
              <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginBottom: 6 }}>{c.summary}</div>
              <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                Mode: <code>{c.summary_mode}</code> · {c.provenance_notes}
              </div>
            </div>
          ))}
          {communities.length === 0 && <p className="page-desc">No communities detected yet.</p>}
        </div>

        <div className="card">
          <h3 className="card-title">Community Subgraph Details</h3>
          {selected ? (
            <div>
              <h4 style={{ margin: '0 0 8px' }}>{selected.community.name}</h4>
              <p className="page-desc" style={{ marginBottom: 12 }}>{selected.community.summary}</p>
              <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 6 }}>Member Entities ({selected.nodes.length})</div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 14 }}>
                {selected.nodes.map((n) => (
                  <span key={n.entity_id} className="badge badge-blue">
                    {n.canonical_name} ({n.entity_type})
                  </span>
                ))}
              </div>
              <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 6 }}>Internal Relationships ({selected.edges.length})</div>
              {selected.edges.map((e) => (
                <div key={e.rel_id} style={{ fontSize: 12.5, padding: '6px 0', borderBottom: '1px solid var(--border-color)' }}>
                  <strong>{e.source_name}</strong> <code>-[{e.relationship_type}]-&gt;</code> <strong>{e.target_name}</strong>
                </div>
              ))}
            </div>
          ) : (
            <p className="page-desc">Select a community on the left to inspect its subgraph and source documents.</p>
          )}
        </div>
      </div>
    </div>
  )
}
