"""Tests for LangGraph workflows, FastAPI endpoints, citation validation, and insufficient evidence."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_api_health_demo_query_and_insufficient_evidence(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # Load synthetic demo
    r_demo = client.post("/api/demo/load")
    assert r_demo.status_code == 200
    assert r_demo.json()["documents_loaded"] == 9

    # Multi-hop query
    r_q = client.post(
        "/api/query",
        json={
            "question": "Trace how Maya Lin connects to Zero-Trust Access Policy through Project Helios and Telemetry Gateway.",
            "mode": "multi_hop",
            "top_k": 6,
            "max_hops": 4,
            "external_ai_consent": True,
        },
    )
    assert r_q.status_code == 200
    data = r_q.json()
    assert data["status"] == "completed"
    assert len(data["citations"]) >= 1
    assert all(c["verified"] is True for c in data["citations"])
    assert len(data["trace"]) >= 6

    # Unanswerable query -> insufficient evidence
    r_un = client.post(
        "/api/query",
        json={
            "question": "What is Maya Lin's 2026 salary in euros?",
            "mode": "local",
            "top_k": 5,
            "max_hops": 2,
            "external_ai_consent": False,
        },
    )
    assert r_un.status_code == 200
    un_data = r_un.json()
    assert un_data["status"] == "insufficient_evidence"
    assert "Insufficient evidence" in un_data["answer"]


def test_upload_consent_and_indexing_endpoints(client: TestClient) -> None:
    files = [("files", ("team.md", b"# Team\nElena Rostova leads Project Nova. Project Nova uses Apache Flink.", "text/markdown"))]
    r_up = client.post("/api/documents/upload", files=files)
    assert r_up.status_code == 200
    doc_id = r_up.json()["uploaded"][0]["document"]["doc_id"]

    # Indexing without consent must fail with 403
    r_no_consent = client.post("/api/documents/index", json={"doc_ids": [doc_id], "external_ai_consent": False})
    assert r_no_consent.status_code == 403

    # Indexing with consent succeeds using fake provider
    r_idx = client.post("/api/documents/index", json={"doc_ids": [doc_id], "external_ai_consent": True})
    assert r_idx.status_code == 200
    assert r_idx.json()["entities_resolved"] >= 3
