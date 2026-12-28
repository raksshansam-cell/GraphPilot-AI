import { useEffect, useState } from 'react'
import { api } from './api/client'
import { CommunitiesTab } from './components/CommunitiesTab'
import { DocumentsTab } from './components/DocumentsTab'
import { EvaluationTab } from './components/EvaluationTab'
import { GraphExplorerTab } from './components/GraphExplorerTab'
import { OverviewTab } from './components/OverviewTab'
import { PipelineTab } from './components/PipelineTab'
import { SettingsTab } from './components/SettingsTab'
import { Sidebar, type TabId } from './components/Sidebar'
import { WorkspaceTab } from './components/WorkspaceTab'
import type { CommunityRecord, ConsentStatus, DocumentRecord, GraphStats, HealthResponse } from './types'

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [stats, setStats] = useState<GraphStats | null>(null)
  const [documents, setDocuments] = useState<DocumentRecord[]>([])
  const [communities, setCommunities] = useState<CommunityRecord[]>([])
  const [consent, setConsent] = useState<ConsentStatus | null>(null)
  const [highlightedNodes, setHighlightedNodes] = useState<string[]>([])

  const refreshAll = async () => {
    try {
      const [h, s, d, c, con] = await Promise.all([
        api.health(),
        api.graphStats(),
        api.listDocuments(),
        api.listCommunities(),
        api.getConsent(),
      ])
      setHealth(h)
      setStats(s)
      setDocuments(d)
      setCommunities(c)
      setConsent(con)
    } catch {
      // Backend might still be starting
    }
  }

  useEffect(() => {
    void refreshAll()
  }, [])

  return (
    <div className="app-shell">
      <Sidebar
        activeTab={activeTab}
        onSelect={setActiveTab}
        nodeCount={stats?.node_count ?? 0}
        edgeCount={stats?.edge_count ?? 0}
      />
      <main className="main-content">
        {activeTab === 'overview' && (
          <OverviewTab health={health} stats={stats} documents={documents} onRefresh={refreshAll} />
        )}
        {activeTab === 'documents' && (
          <DocumentsTab documents={documents} consent={consent} onRefresh={refreshAll} />
        )}
        {activeTab === 'graph' && (
          <GraphExplorerTab communities={communities} highlightedNodeIds={highlightedNodes} />
        )}
        {activeTab === 'workspace' && (
          <WorkspaceTab
            consent={consent}
            onHighlightNodes={setHighlightedNodes}
            onOpenGraph={() => setActiveTab('graph')}
          />
        )}
        {activeTab === 'communities' && <CommunitiesTab communities={communities} />}
        {activeTab === 'pipeline' && <PipelineTab />}
        {activeTab === 'evaluation' && <EvaluationTab />}
        {activeTab === 'settings' && (
          <SettingsTab health={health} consent={consent} onRefresh={refreshAll} />
        )}
      </main>
    </div>
  )
}

export default App
