import cytoscape from 'cytoscape'
import { Download, Search, ZoomIn, ZoomOut, Maximize2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api } from '../api/client'
import type { CommunityRecord, EntityRecord, RelationshipRecord } from '../types'

const TYPE_COLORS: Record<string, string> = {
  Person: '#3b82f6',
  Organization: '#8b5cf6',
  Department: '#a855f7',
  Project: '#06b6d4',
  Product: '#10b981',
  Technology: '#f59e0b',
  Service: '#ec4899',
  Location: '#84cc16',
  Event: '#f43f5e',
  Policy: '#ef4444',
  Concept: '#64748b',
}

interface GraphExplorerTabProps {
  communities: CommunityRecord[]
  highlightedNodeIds?: string[]
}

export function GraphExplorerTab({ communities, highlightedNodeIds = [] }: GraphExplorerTabProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const cyRef = useRef<cytoscape.Core | null>(null)

  const [entities, setEntities] = useState<EntityRecord[]>([])
  const [relationships, setRelationships] = useState<RelationshipRecord[]>([])
  const [search, setSearch] = useState('')
  const [communityFilter, setCommunityFilter] = useState('')
  const [selectedEntity, setSelectedEntity] = useState<EntityRecord | null>(null)

  const loadGraph = async () => {
    const [ents, rels] = await Promise.all([
      api.listEntities(search, communityFilter),
      api.listRelationships(),
    ])
    setEntities(ents)
    setRelationships(rels)
  }

  useEffect(() => {
    void loadGraph()
  }, [communityFilter])

  useEffect(() => {
    if (!containerRef.current) return
    const entIds = new Set(entities.map((e) => e.entity_id))
    const highlightSet = new Set(highlightedNodeIds)

    const elements: cytoscape.ElementDefinition[] = [
      ...entities.map((e) => ({
        data: {
          id: e.entity_id,
          label: e.canonical_name,
          type: e.entity_type,
          color: TYPE_COLORS[e.entity_type] || '#64748b',
          highlighted: highlightSet.has(e.entity_id) ? 1 : 0,
        },
      })),
      ...relationships
        .filter((r) => entIds.has(r.source_entity_id) && entIds.has(r.target_entity_id))
        .map((r) => ({
          data: {
            id: r.rel_id,
            source: r.source_entity_id,
            target: r.target_entity_id,
            label: r.relationship_type,
          },
        })),
    ]

    if (cyRef.current) {
      cyRef.current.destroy()
    }

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: [
        {
          selector: 'node',
          style: {
            label: 'data(label)',
            'background-color': 'data(color)',
            color: '#f1f5f9',
            'font-size': 11,
            'text-valign': 'bottom',
            'text-margin-y': 5,
            width: 28,
            height: 28,
            'border-width': 2,
            'border-color': '#0f172a',
          },
        },
        {
          selector: 'node[highlighted = 1]',
          style: {
            'border-width': 4,
            'border-color': '#facc15',
            width: 34,
            height: 34,
          },
        },
        {
          selector: 'edge',
          style: {
            width: 1.6,
            'line-color': '#475569',
            'target-arrow-color': '#64748b',
            'target-arrow-shape': 'triangle',
            'curve-style': 'bezier',
            label: 'data(label)',
            'font-size': 9,
            color: '#94a3b8',
            'text-rotation': 'autorotate',
          },
        },
      ],
      layout: {
        name: 'cose',
        animate: false,
        nodeRepulsion: () => 8000,
        idealEdgeLength: () => 110,
      },
    })

    cy.on('tap', 'node', (evt) => {
      const id = evt.target.id()
      const found = entities.find((e) => e.entity_id === id) || null
      setSelectedEntity(found)
    })

    cyRef.current = cy
    return () => {
      cy.destroy()
      cyRef.current = null
    }
  }, [entities, relationships, highlightedNodeIds])

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Knowledge Graph Explorer</h1>
          <p className="page-desc">
            Interactive directed graph. Drag nodes, zoom/pan, filter by community, or inspect entity provenance.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <a className="btn" href="/api/graph/export?format=json" download="graphpilot_export.json">
            <Download size={14} /> JSON
          </a>
          <a className="btn" href="/api/graph/export?format=graphml" download="graphpilot_export.graphml">
            <Download size={14} /> GraphML
          </a>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 14, display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
        <input
          className="input"
          placeholder="Search entities..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && void loadGraph()}
          style={{ minWidth: 220 }}
        />
        <button className="btn" onClick={() => void loadGraph()}>
          <Search size={14} /> Search
        </button>

        <select className="select" value={communityFilter} onChange={(e) => setCommunityFilter(e.target.value)}>
          <option value="">All Communities</option>
          {communities.map((c) => (
            <option key={c.community_id} value={c.community_id}>
              {c.name} ({c.size})
            </option>
          ))}
        </select>

        <div style={{ marginLeft: 'auto', display: 'flex', gap: 6 }}>
          <button className="btn" onClick={() => cyRef.current?.zoom(cyRef.current.zoom() * 1.2)}>
            <ZoomIn size={14} />
          </button>
          <button className="btn" onClick={() => cyRef.current?.zoom(cyRef.current.zoom() * 0.8)}>
            <ZoomOut size={14} />
          </button>
          <button className="btn" onClick={() => cyRef.current?.fit()}>
            <Maximize2 size={14} /> Fit
          </button>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: selectedEntity ? '1fr 340px' : '1fr', gap: 16 }}>
        <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
          <div ref={containerRef} style={{ width: '100%', height: 540, background: '#090d16' }} />
        </div>

        {selectedEntity && (
          <div className="card" style={{ maxHeight: 540, overflowY: 'auto' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="badge badge-blue">{selectedEntity.entity_type}</span>
              <button className="btn" onClick={() => setSelectedEntity(null)}>Close</button>
            </div>
            <h3 style={{ margin: '10px 0 6px' }}>{selectedEntity.canonical_name}</h3>
            <p className="page-desc" style={{ marginBottom: 12 }}>{selectedEntity.description}</p>
            <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 10 }}>
              <div>PageRank: <strong>{selectedEntity.pagerank}</strong></div>
              <div>Centrality: <strong>{selectedEntity.degree_centrality}</strong></div>
              <div>Sources: <strong>{selectedEntity.source_doc_ids.length}</strong> doc(s)</div>
            </div>
            {selectedEntity.evidence_excerpts.length > 0 && (
              <div>
                <div style={{ fontWeight: 600, fontSize: 12.5, marginBottom: 6 }}>Supporting Excerpts</div>
                {selectedEntity.evidence_excerpts.map((ex, i) => (
                  <div
                    key={i}
                    style={{
                      background: 'var(--bg-primary)',
                      padding: 8,
                      borderRadius: 6,
                      fontSize: 12,
                      color: 'var(--text-secondary)',
                      marginBottom: 6,
                    }}
                  >
                    {ex}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
