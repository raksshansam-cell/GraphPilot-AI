"""End-to-end integration test: ingest -> extract -> persist -> communities -> multi-hop -> cleanup."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_full_end_to_end_lifecycle(client: TestClient) -> None:
    # 1. Upload document
    content = (
        b"# Project Nova Spec\n"
        b"Elena Rostova leads Project Nova. Project Nova uses Apache Flink for real-time stream processing.\n"
    )
    r_up = client.post(
        "/api/documents/upload",
        files=[("files", ("nova_spec.md", content, "text/markdown"))],
    )
    assert r_up.status_code == 200
    doc_id = r_up.json()["uploaded"][0]["document"]["doc_id"]

    # 2. Grant consent & run 9-node indexing workflow
    client.post("/api/privacy/consent", data={"granted": "true"})
    r_idx = client.post("/api/documents/index", json={"doc_ids": [doc_id], "external_ai_consent": True})
    assert r_idx.status_code == 200
    assert r_idx.json()["communities_detected"] >= 1

    # 3. Verify graph stats & communities
    stats = client.get("/api/graph/stats").json()
    assert stats["node_count"] >= 3
    assert stats["edge_count"] >= 2

    # 4. Multi-hop retrieval
    r_q = client.post(
        "/api/query",
        json={
            "question": "How is Elena Rostova connected to Apache Flink?",
            "mode": "multi_hop",
            "top_k": 5,
            "max_hops": 3,
            "external_ai_consent": True,
        },
    )
    assert r_q.status_code == 200
    q_data = r_q.json()
    assert q_data["status"] == "completed"
    assert len(q_data["graph_paths"]) >= 1
    assert any(c["verified"] for c in q_data["citations"])

    # 5. Delete document & verify provenance cleanup
    r_del = client.delete(f"/api/documents/{doc_id}")
    assert r_del.status_code == 200
    assert r_del.json()["removed_entities"] >= 3
    assert client.get("/api/graph/stats").json()["node_count"] == 0
