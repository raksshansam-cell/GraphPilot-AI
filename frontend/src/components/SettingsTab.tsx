import { CheckCircle2, ShieldAlert } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { ConsentStatus, HealthResponse } from '../types'

interface SettingsTabProps {
  health: HealthResponse | null
  consent: ConsentStatus | null
  onRefresh: () => Promise<void>
}

export function SettingsTab({ health, consent, onRefresh }: SettingsTabProps) {
  const [history, setHistory] = useState<Array<Record<string, unknown>>>([])
  const [verifyResults, setVerifyResults] = useState<Array<Record<string, unknown>>>([])
  const [verifying, setVerifying] = useState(false)

  useEffect(() => {
    void api.getHistory().then(setHistory)
  }, [])

  const handleToggleConsent = async () => {
    await api.setConsent(!(consent?.external_ai_consent_granted ?? false))
    await onRefresh()
  }

  const handleVerifyProviders = async () => {
    setVerifying(true)
    try {
      const res = await api.verifyProviders()
      setVerifyResults(res.providers)
    } finally {
      setVerifying(false)
    }
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">History & Settings</h1>
          <p className="page-desc">
            Manage external AI privacy consent, verify Groq/Gemini connectivity, and review past research queries.
          </p>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="card-title"><ShieldAlert size={15} /> Privacy & External AI Consent</h3>
          <p className="page-desc" style={{ marginBottom: 12 }}>
            {consent?.disclosure}
          </p>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <button
              className={`btn ${consent?.external_ai_consent_granted ? 'btn-danger' : 'btn-primary'}`}
              onClick={() => void handleToggleConsent()}
            >
              {consent?.external_ai_consent_granted ? 'Revoke External AI Consent' : 'Grant External AI Consent'}
            </button>
            <span className={`badge ${consent?.external_ai_consent_granted ? 'badge-green' : 'badge-amber'}`}>
              {consent?.external_ai_consent_granted ? 'Consent Granted' : 'Consent Not Granted'}
            </span>
          </div>
        </div>

        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <h3 className="card-title" style={{ margin: 0 }}><CheckCircle2 size={15} /> Provider Verification</h3>
            <button className="btn" onClick={() => void handleVerifyProviders()} disabled={verifying}>
              {verifying ? 'Checking...' : 'Verify Live Connectivity'}
            </button>
          </div>
          {verifyResults.length > 0 ? (
            verifyResults.map((r, i) => (
              <div key={i} style={{ fontSize: 13, padding: '6px 0', borderBottom: '1px solid var(--border-color)' }}>
                <strong style={{ textTransform: 'capitalize' }}>{String(r.provider)}</strong> (<code>{String(r.model)}</code>):{' '}
                <span className={`badge ${r.ok ? 'badge-green' : 'badge-amber'}`}>{String(r.status)}</span>
              </div>
            ))
          ) : (
            <pre style={{ fontSize: 12, color: 'var(--text-secondary)', overflowX: 'auto' }}>
              {JSON.stringify(health?.config || {}, null, 2)}
            </pre>
          )}
        </div>
      </div>

      <div className="card">
        <h3 className="card-title">Query History ({history.length})</h3>
        <table className="table">
          <thead>
            <tr>
              <th>Question</th>
              <th>Mode</th>
              <th>Status</th>
              <th>Execution</th>
              <th>Latency</th>
            </tr>
          </thead>
          <tbody>
            {history.map((h, i) => (
              <tr key={i}>
                <td>{String(h.question)}</td>
                <td><span className="badge badge-blue">{String(h.mode)}</span></td>
                <td><span className="badge">{String(h.status)}</span></td>
                <td>{String(h.execution_mode)}</td>
                <td>{String(h.latency_ms)} ms</td>
              </tr>
            ))}
            {history.length === 0 && (
              <tr>
                <td colSpan={5} style={{ textAlign: 'center', color: 'var(--text-secondary)' }}>
                  No queries recorded yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}
