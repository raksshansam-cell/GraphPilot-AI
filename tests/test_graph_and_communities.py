"""Tests for NetworkX graph construction, persistence, communities, shortest path, and deletion cleanup."""

from __future__ import annotations

from backend.database import Database
from backend.demo.loader import load_synthetic_demo_workspace
from backend.graph.communities import detect_communities
from backend.graph.engine import KnowledgeGraphEngine


def test_graph_persistence_communities_paths_and_export(temp_settings, test_db: Database, test_embedder) -> None:
    engine = KnowledgeGraphEngine(test_db)
    summary = load_synthetic_demo_workspace(temp_settings, test_db, engine, test_embedder)
    assert summary["documents_loaded"] == 9
    assert summary["entities_loaded"] >= 30
    assert summary["communities_detected"] >= 1

    # Reconstruct graph from SQLite (simulating app restart)
    reloaded_engine = KnowledgeGraphEngine(test_db)
    assert reloaded_engine.graph.number_of_nodes() == engine.graph.number_of_nodes()
    assert reloaded_engine.graph.number_of_edges() == engine.graph.number_of_edges()

    # Shortest path / multi-hop: Maya Lin -> Project Helios -> Apache Kafka -> Telemetry Gateway
    maya = next(e for e in reloaded_engine.entities_by_id.values() if e.canonical_name == "Maya Lin")
    gw = next(e for e in reloaded_engine.entities_by_id.values() if e.canonical_name == "Telemetry Gateway")
    path = reloaded_engine.shortest_path(maya.entity_id, gw.entity_id, max_hops=4)
    assert path is not None
    assert "Maya Lin" in path.node_names and "Telemetry Gateway" in path.node_names

    # Exports
    assert '"nodes"' in reloaded_engine.export_json()
    assert "<graphml" in reloaded_engine.export_graphml()

    # Document deletion and provenance cleanup
    before_nodes = reloaded_engine.graph.number_of_nodes()
    doc_09 = next(d for d in test_db.list_documents() if d.original_filename == "09_incident_report_2026.md")
    cleanup = test_db.delete_document_and_cleanup_provenance(doc_09.doc_id)
    assert cleanup["removed_entities"] >= 1  # INC-2026-041 only existed in doc 09
    reloaded_engine.rebuild_from_db()
    assert reloaded_engine.graph.number_of_nodes() < before_nodes
    detect_communities(reloaded_engine, test_db)
