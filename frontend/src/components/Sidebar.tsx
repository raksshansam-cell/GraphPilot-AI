import {
  Activity,
  BarChart3,
  FileText,
  GitBranch,
  History,
  Layers,
  LayoutDashboard,
  MessageSquare,
  Network,
} from 'lucide-react'

export type TabId =
  | 'overview'
  | 'documents'
  | 'graph'
  | 'workspace'
  | 'communities'
  | 'pipeline'
  | 'evaluation'
  | 'settings'

const NAV_ITEMS: Array<{ id: TabId; label: string; icon: typeof LayoutDashboard }> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'documents', label: 'Document Library', icon: FileText },
  { id: 'graph', label: 'Graph Explorer', icon: Network },
  { id: 'workspace', label: 'GraphRAG Workspace', icon: MessageSquare },
  { id: 'communities', label: 'Communities', icon: Layers },
  { id: 'pipeline', label: 'LangGraph Pipeline', icon: GitBranch },
  { id: 'evaluation', label: 'Evaluation', icon: BarChart3 },
  { id: 'settings', label: 'History & Settings', icon: History },
]

interface SidebarProps {
  activeTab: TabId
  onSelect: (tab: TabId) => void
  nodeCount: number
  edgeCount: number
}

export function Sidebar({ activeTab, onSelect, nodeCount, edgeCount }: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <Activity size={24} color="#3b82f6" />
        <div>
          <div className="brand-title">GraphPilot AI</div>
          <div className="brand-sub">Knowledge Graph RAG</div>
        </div>
      </div>

      <nav style={{ flex: 1 }}>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon
          return (
            <button
              key={item.id}
              className={`nav-item ${activeTab === item.id ? 'active' : ''}`}
              onClick={() => onSelect(item.id)}
            >
              <Icon size={17} />
              <span>{item.label}</span>
            </button>
          )
        })}
      </nav>

      <div
        style={{
          padding: '12px',
          borderRadius: '8px',
          background: 'var(--bg-primary)',
          border: '1px solid var(--border-color)',
          fontSize: '12px',
          color: 'var(--text-secondary)',
        }}
      >
        <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: 4 }}>
          Active Graph
        </div>
        <div>{nodeCount} entities · {edgeCount} edges</div>
      </div>
    </aside>
  )
}
