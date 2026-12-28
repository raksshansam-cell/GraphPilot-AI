import { Eye, FileUp, Play, RefreshCw, Trash2 } from 'lucide-react'
import { useRef, useState } from 'react'
import { api } from '../api/client'
import type { ConsentStatus, DocumentRecord } from '../types'

interface DocumentsTabProps {
  documents: DocumentRecord[]
  consent: ConsentStatus | null
  onRefresh: () => Promise<void>
}

export function DocumentsTab({ documents, consent, onRefresh }: DocumentsTabProps) {
  const inputRef = useRef<HTMLInputElement | null>(null)
  const [dragging, setDragging] = useState(false)
  const [statusMsg, setStatusMsg] = useState<string | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const [warnings, setWarnings] = useState<string[]>([])
  const [retryable, setRetryable] = useState(false)
  const [indexing, setIndexing] = useState(false)
  const [previewDoc, setPreviewDoc] = useState<{ title: string; text: string } | null>(null)

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return
    setErrorMsg(null)
    setWarnings([])
    setStatusMsg('Uploading and validating documents...')
    try {
      const res = await api.uploadDocuments(Array.from(files))
      const rejText = res.rejected.map((r) => `${r.filename}: ${r.reason}`).join(' | ')
      if (rejText) setErrorMsg(`Rejected: ${rejText}`)
      setStatusMsg(`Uploaded ${res.uploaded.length} file(s).`)
      await onRefresh()
    } catch (e) {
      setErrorMsg(String(e))
      setStatusMsg(null)
    }
  }

  const handleIndex = async (docIds: string[], resume = true) => {
    setErrorMsg(null)
    setWarnings([])
    setRetryable(false)
    setIndexing(true)
    setStatusMsg(resume ? 'Resuming 9-node LangGraph Indexing Workflow in controlled batches...' : 'Running 9-node LangGraph Indexing Workflow...')
    try {
      const res = await api.indexDocuments(docIds, 'auto', consent?.external_ai_consent_granted ?? false, resume, 3)
      setStatusMsg(
        `Indexing ${res.status}: ${res.chunks_created} chunks, ${res.entities_resolved} entities, ${res.relationships_validated} relationships` +
          (res.failed_chunks_count > 0 ? ` (${res.failed_chunks_count} chunk(s) failed — safe to Resume).` : '.')
      )
      setRetryable(res.retryable)
      if (res.warnings.length > 0) {
        setWarnings(res.warnings)
      }
      await onRefresh()
    } catch (e) {
      setErrorMsg(String(e))
      setRetryable(true)
      setStatusMsg(null)
    } finally {
      setIndexing(false)
    }
  }

  const handlePreview = async (doc: DocumentRecord) => {
    try {
      const res = await api.previewDocument(doc.doc_id)
      setPreviewDoc({ title: doc.original_filename, text: res.preview })
    } catch (e) {
      setErrorMsg(String(e))
    }
  }

  const handleDelete = async (docId: string) => {
    try {
      await api.deleteDocument(docId)
      setStatusMsg('Document deleted and graph provenance updated.')
      await onRefresh()
    } catch (e) {
      setErrorMsg(String(e))
    }
  }

  const pendingOrFailedIds = documents
    .filter((d) => !d.is_demo && d.status !== 'indexed')
    .map((d) => d.doc_id)

  const statusBadgeClass = (st: string) => {
    if (st === 'indexed') return 'badge-green'
    if (st === 'failed') return 'badge-rose'
    return 'badge-amber'
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Document Library</h1>
          <p className="page-desc">
            Upload PDF, DOCX, TXT, Markdown, or CSV files. Batched indexing with checkpointed resume is enabled.
          </p>
        </div>
        <button
          className="btn btn-primary"
          disabled={indexing || pendingOrFailedIds.length === 0}
          onClick={() => void handleIndex(pendingOrFailedIds, true)}
        >
          <Play size={15} />
          {indexing ? 'Indexing...' : `Index / Resume Pending (${pendingOrFailedIds.length})`}
        </button>
      </div>

      {statusMsg && <div className="alert alert-amber">{statusMsg}</div>}
      {errorMsg && (
        <div className="alert alert-rose" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
          <span>{errorMsg}</span>
          {retryable && pendingOrFailedIds.length > 0 && (
            <button className="btn" onClick={() => void handleIndex(pendingOrFailedIds, true)} disabled={indexing}>
              <RefreshCw size={13} /> Retry Failed
            </button>
          )}
        </div>
      )}
      {warnings.length > 0 && (
        <div className="alert alert-amber">
          <strong>Provider / Extraction Warnings ({warnings.length}):</strong>
          <ul style={{ margin: '6px 0 0 18px', padding: 0, fontSize: 12.5 }}>
            {warnings.slice(0, 6).map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      <div
        className={`dropzone ${dragging ? 'dragging' : ''}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          void handleFiles(e.dataTransfer.files)
        }}
        style={{ marginBottom: 20 }}
      >
        <FileUp size={28} color="#60a5fa" />
        <div style={{ marginTop: 8, fontWeight: 600 }}>Drop files here or click to browse</div>
        <div className="page-desc">Supported: .pdf, .docx, .txt, .md, .csv (max 20 MB)</div>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept=".pdf,.docx,.txt,.md,.markdown,.csv"
          style={{ display: 'none' }}
          onChange={(e) => void handleFiles(e.target.files)}
        />
      </div>

      <div className="card" style={{ marginBottom: 20 }}>
        <table className="table">
          <thead>
            <tr>
              <th>Filename</th>
              <th>Type</th>
              <th>Status</th>
              <th>Chunks</th>
              <th>Entities</th>
              <th>Edges</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {documents.map((doc) => (
              <tr key={doc.doc_id}>
                <td>
                  <div style={{ fontWeight: 600 }}>{doc.original_filename}</div>
                  {doc.is_demo && <span className="badge badge-blue">Synthetic Demo</span>}
                  {doc.error_message && <div style={{ color: '#fb7185', fontSize: 12, marginTop: 3 }}>{doc.error_message}</div>}
                </td>
                <td>{doc.file_type.toUpperCase()}</td>
                <td>
                  <span className={`badge ${statusBadgeClass(doc.status)}`}>
                    {doc.status}
                  </span>
                </td>
                <td>{doc.chunk_count}</td>
                <td>{doc.entity_count}</td>
                <td>{doc.relationship_count}</td>
                <td>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button className="btn" onClick={() => void handlePreview(doc)} title="Preview">
                      <Eye size={14} />
                    </button>
                    {!doc.is_demo && (
                      <button
                        className="btn"
                        onClick={() => void handleIndex([doc.doc_id], doc.status !== 'indexed')}
                        title={doc.status === 'indexed' ? 'Reindex from scratch' : 'Resume indexing'}
                        disabled={indexing}
                      >
                        <RefreshCw size={14} />
                      </button>
                    )}
                    <button className="btn btn-danger" onClick={() => void handleDelete(doc.doc_id)} title="Delete">
                      <Trash2 size={14} />
                    </button>
                  </div>
                </td>
              </tr>
            ))}
            {documents.length === 0 && (
              <tr>
                <td colSpan={7} style={{ textAlign: 'center', color: 'var(--text-secondary)' }}>
                  No documents uploaded yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {previewDoc && (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
            <h3 className="card-title" style={{ margin: 0 }}>Preview: {previewDoc.title}</h3>
            <button className="btn" onClick={() => setPreviewDoc(null)}>Close</button>
          </div>
          <pre style={{ whiteSpace: 'pre-wrap', fontSize: 12.5, color: 'var(--text-secondary)', maxHeight: 320, overflowY: 'auto' }}>
            {previewDoc.text}
          </pre>
        </div>
      )}
    </div>
  )
}
