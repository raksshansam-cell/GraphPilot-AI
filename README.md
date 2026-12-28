# GraphPilot AI — Knowledge Graph RAG Intelligence System

GraphPilot AI is an independently developed Knowledge Graph Retrieval-Augmented Generation (GraphRAG) research platform that transforms unstructured documents into grounded entities, directional relationships, Louvain/modularity graph communities, and source-cited answers.

> **Attribution & Distinction**: GraphPilot AI is an original implementation **inspired by** the architectural concepts of [Microsoft GraphRAG](https://github.com/microsoft/graphrag) (chunking, LLM-driven entity/relationship extraction, community detection, and local/global query strategies). It does **not** duplicate or modify Microsoft's codebase, and is built independently using FastAPI, LangGraph, NetworkX, SQLite, FastEmbed, React, TypeScript, and Cytoscape.js.

---

## Key Features

- **Multi-Format Document Ingestion**: Supports PDF (`pypdf`, with explicit rejection of scanned/image-only PDFs), DOCX (`python-docx`), TXT, Markdown (with heading provenance), and CSV. Includes SHA-256 deduplication, configurable chunking/overlap, preview, reindexing, and provenance-aware deletion.
- **Structured AI Extraction & Grounding**: Live LLM entity and directional relationship extraction via **Groq** (`openai/gpt-oss-20b`) and **Gemini** (`gemini-3.5-flash-lite`) with automatic fallback, strict Pydantic validation, conservative entity resolution, and excerpt grounding checks.
- **NetworkX Knowledge Graph & Communities**: Directed `MultiDiGraph` persisted in SQLite (WAL mode), supporting PageRank, degree centrality, bounded multi-hop traversal, shortest-path discovery, Louvain/greedy-modularity community detection, and JSON/GraphML export.
- **Four Research Modes**:
  1. **Local Graph Search** (entity matching + 1-hop neighborhood + source chunks)
  2. **Global Community Search** (community ranking + summaries + provenance)
  3. **Multi-Hop Graph Search** (bounded path traversal returning actual graph path evidence)
  4. **Baseline Semantic RAG** (CPU-compatible local FastEmbed `BAAI/bge-small-en-v1.5` vector retrieval)
- **Bounded LangGraph Workflows**: Separate 9-node Indexing and Query `StateGraph` pipelines with conditional routing, node-level latency traces, and explicit statuses (`completed`, `partially_completed`, `insufficient_evidence`, `failed`).
- **Privacy & Security Controls**: Localhost-only binding (`127.0.0.1`), path-traversal prevention, parameterized SQLite queries, prompt-injection data delimiters, secret redaction, and backend-enforced external AI consent.
- **Interactive Dark-Theme Dashboard**: React + TypeScript + Vite + Cytoscape.js UI with 8 functional views and safe Markdown rendering.

---

## Architecture Diagram

```mermaid
flowchart TD
    UI["React + TypeScript + Cytoscape.js UI (127.0.0.1:5173)"] --> API["FastAPI REST Server (127.0.0.1:8000)"]
    API --> SEC["Security & Consent Guard"]
    API --> LG_IDX["LangGraph Indexing StateGraph (9 Nodes)"]
    API --> LG_QRY["LangGraph Query StateGraph (9 Nodes)"]
    LG_IDX --> ING["Extractors + Chunker + FastEmbed"]
    LG_IDX --> PROV["Provider Manager (Groq / Gemini + Fallback)"]
    LG_QRY --> PROV
    LG_IDX --> NX["NetworkX MultiDiGraph + Louvain Communities"]
    LG_QRY --> NX
    NX --> DB["SQLite Persistence (WAL Mode)"]
    ING --> DB
```

---

## Indexing Workflow

```mermaid
flowchart LR
    A["1. Document Analyzer"] --> B["2. Text Chunker"]
    B --> C["3. Entity Extraction Agent"]
    C --> D["4. Relationship Extraction Agent"]
    D --> E["5. Evidence Validator"]
    E --> F["6. Entity Resolution Agent"]
    F --> G["7. Knowledge Graph Builder"]
    G --> H["8. Community Detection"]
    H --> I["9. Community Summary Agent"]
```

---

## Query Workflow

```mermaid
flowchart LR
    S["1. Supervisor"] --> QA["2. Query Analyzer"]
    QA --> EM["3. Entity Matcher"]
    EM -->|local / semantic_rag| GR["4a. Graph / Semantic Retriever"]
    EM -->|global| CR["4b. Community Retriever"]
    EM -->|multi_hop| MH["4c. Multi-Hop Reasoning"]
    GR --> EV["5. Evidence Validator"]
    CR --> EV
    MH --> EV
    EV --> AG["6. Answer Generation Agent"]
    AG --> CV["7. Citation Validator"]
```

---

## Knowledge Graph Schema

- **Entities (`EntityRecord`)**: `Person`, `Organization`, `Department`, `Project`, `Product`, `Technology`, `Service`, `Location`, `Event`, `Policy`, `Concept` — storing `entity_id`, `canonical_name`, `description`, `aliases`, `source_doc_ids`, `source_chunk_ids`, `evidence_excerpts`, `degree_centrality`, `pagerank`, `community_id`.
- **Relationships (`RelationshipRecord`)**: Directional edges (`WORKS_FOR`, `MANAGES`, `OWNS`, `DEVELOPED`, `USES`, `DEPENDS_ON`, `LOCATED_IN`, `RESPONSIBLE_FOR`, `GOVERNED_BY`, `INTEGRATES_WITH`, `PART_OF`, `SUPPORTS`, `RELATED_TO`) with `is_inferred` flag and grounded `evidence_excerpts`.
- **Communities (`CommunityRecord`)**: Louvain clusters with `member_entity_ids`, `internal_rel_ids`, `key_entities`, `source_doc_ids`, `summary`, and `summary_mode`.

---

## Folder Structure

```text
GraphPilot-AI/
├── backend/
│   ├── main.py              # FastAPI app & REST endpoints
│   ├── config.py            # Settings & secret redaction
│   ├── schemas.py           # Strict Pydantic schemas
│   ├── database.py          # SQLite WAL persistence & provenance cleanup
│   ├── security.py          # Path safety, consent & prompt-injection defense
│   ├── providers/           # Groq, Gemini, and ProviderManager fallback
│   ├── ingestion/           # PDF/DOCX/TXT/MD/CSV extractors, chunker, FastEmbed
│   ├── extraction/          # Entity/relationship extraction & excerpt validator
│   ├── graph/               # NetworkX engine, Louvain communities, 4 retrieval modes
│   ├── workflows/           # 9-node LangGraph indexing & query StateGraphs
│   ├── demo/                # Synthetic AetherWorks Systems KB loader
│   └── evaluation/          # 16-question benchmark & comparison runner
├── data/
│   └── demo/                # 9 synthetic docs + ground_truth.json + benchmarks.json
├── frontend/                # React + TypeScript + Vite + Cytoscape.js dashboard
├── tests/                   # Unit & E2E integration tests
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Installation (Windows Git Bash)

```bash
cd /c/Users/ASUS/GitHub-Projects/GraphPilot-AI

# 1. Install Python dependencies with uv
uv sync

# 2. Install Frontend dependencies
cd frontend
npm install
cd ..

# 3. Configure environment
cp .env.example .env
# Edit .env to add GROQ_API_KEY and/or GEMINI_API_KEY if using live LLMs
```

---

## Startup Commands (Windows Git Bash)

Start the **Backend** (Terminal 1):
```bash
cd /c/Users/ASUS/GitHub-Projects/GraphPilot-AI
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Swagger API documentation is available at `http://127.0.0.1:8000/docs`.

Start the **Frontend** (Terminal 2):
```bash
cd /c/Users/ASUS/GitHub-Projects/GraphPilot-AI/frontend
npm run dev
```
Open the dashboard at `http://127.0.0.1:5173`.

---

## Example Research Questions

1. **Multi-Hop**: *"Trace how Maya Lin connects to the Zero-Trust Access Policy through Project Helios and Telemetry Gateway."*
2. **Direct / Local**: *"Which technologies does VaultGuard use?"*
3. **Global Community**: *"Provide an overall summary of the engineering departments, core products, and security policies at AetherWorks Systems."*
4. **Abstention (Unanswerable)**: *"What is the annual salary of Maya Lin in 2026?"* → Returns `"Insufficient evidence in the indexed knowledge graph."`

---

## Evaluation Methodology & Actual Verification Results

- **Dataset**: 9 original synthetic enterprise documents (*AetherWorks Systems*), 32 ground-truth entities, 41 ground-truth relationships, and 16 benchmark questions (direct entity, relationship, 2-hop, 3-hop, cross-document, global community, and unanswerable).
- **Metrics**: Entity/Relationship Precision, Recall, F1; Retrieval Recall@K and MRR (over answerable questions); Multi-Hop Path Accuracy; Citation Validity; Abstention Accuracy (over unanswerable questions); and Retrieval Latency.

### Live Extracted Graph Benchmark (vs. Ground Truth, `top_k=6`, `max_hops=3`)
Live extraction via Groq (`openai/gpt-oss-20b`) + Gemini (`gemini-3.5-flash-lite`) fallback with `FastEmbed` (`BAAI/bge-small-en-v1.5`) produced **61 entities, 72 relationships, and 22 communities** across the 9 documents (`Entity F1 = 0.7805`, `Relationship F1 = 0.4071` against the 32/41 ground-truth labels):

| Mode | Recall@6 | MRR | Multi-Hop Path Acc | Citation Validity | Abstention Acc |
| --- | --- | --- | --- | --- | --- |
| `multi_hop` | 1.0000 | 0.8810 | 0.6667 | 1.0000 | 1.0000 |
| `local` | 1.0000 | 0.8452 | 0.7778 | 1.0000 | 1.0000 |
| `global` | 0.9286 | 0.8214 | 0.4444 | 1.0000 | 1.0000 |
| `semantic_rag` | 1.0000 | 0.9643 | 0.0000 | 1.0000 | 1.0000 |

*(Note: Baseline `semantic_rag` achieves high document-level Recall@6 and MRR on this small corpus, while graph modes provide explicit multi-hop path evidence and entity/relationship grounding. Synthetic demo fixture evaluation is kept separate from live LLM extraction.)*

### Automated Checks
- `uv run pytest -v`: **24 passed, 0 failed** (deterministic fake providers + offline hash embeddings for unit/regression tests, including bounded citation-aware regeneration).
- `uv run ruff check .`: **All checks passed** (`0` errors).
- `npm run build` (`tsc -b && vite build`): **Succeeded** (`dist/` production bundle built cleanly).

---

## Privacy & Security Boundaries

- **Explicit Consent**: External AI transmission to Groq or Gemini is blocked on the backend (`HTTP 403`) until the user explicitly grants consent.
- **Untrusted Data**: Uploaded documents are wrapped in `<DOCUMENT_EXCERPT untrusted="true">` delimiters; extracted text is never executed.
- **Localhost Binding**: Backend (`127.0.0.1:8000`) and frontend (`127.0.0.1:5173`) bind to localhost only.

## Remaining Limitations

- Scanned/image-only PDFs without embedded text are rejected (OCR is not bundled).
- Live LLM extraction quality depends on external provider availability and rate limits; offline mode uses the explicitly labeled synthetic demo fixture and deterministic statistics.
