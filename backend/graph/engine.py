"""NetworkX MultiDiGraph knowledge graph engine with persistence and bounded traversal."""

from __future__ import annotations

import io
import json
from collections import deque
from typing import Any

import networkx as nx

from backend.database import Database
from backend.schemas import EntityRecord, EntityType, GraphPathEvidence, RelationshipRecord


class KnowledgeGraphEngine:
    """Directed multi-relational knowledge graph built on NetworkX and persisted in SQLite."""

    MAX_TRAVERSAL_NODES = 120

    def __init__(self, db: Database) -> None:
        self.db = db
        self.graph = nx.MultiDiGraph()
        self.entities_by_id: dict[str, EntityRecord] = {}
        self.rels_by_id: dict[str, RelationshipRecord] = {}
        self.rebuild_from_db()

    def rebuild_from_db(self) -> None:
        """Reconstruct the in-memory NetworkX graph from SQLite."""
        self.graph.clear()
        self.entities_by_id.clear()
        self.rels_by_id.clear()

        entities = self.db.list_entities()
        rels = self.db.list_relationships()

        for ent in entities:
            self.entities_by_id[ent.entity_id] = ent
            self.graph.add_node(
                ent.entity_id,
                canonical_name=ent.canonical_name,
                entity_type=ent.entity_type.value,
                description=ent.description,
                community_id=ent.community_id or "",
                is_demo=ent.is_demo,
            )

        for rel in rels:
            if rel.source_entity_id not in self.entities_by_id or rel.target_entity_id not in self.entities_by_id:
                continue
            self.rels_by_id[rel.rel_id] = rel
            self.graph.add_edge(
                rel.source_entity_id,
                rel.target_entity_id,
                key=rel.rel_id,
                rel_id=rel.rel_id,
                relationship_type=rel.relationship_type,
                description=rel.description,
                is_inferred=rel.is_inferred,
            )

    def compute_metrics_and_persist(self) -> None:
        """Compute degree centrality and PageRank and persist to SQLite."""
        if self.graph.number_of_nodes() == 0:
            return
        deg = nx.degree_centrality(self.graph)
        try:
            pr = nx.pagerank(self.graph, alpha=0.85) if self.graph.number_of_edges() > 0 else {
                n: 1.0 / self.graph.number_of_nodes() for n in self.graph.nodes()
            }
        except Exception:
            pr = {n: 1.0 / self.graph.number_of_nodes() for n in self.graph.nodes()}

        updated: list[EntityRecord] = []
        for eid, ent in self.entities_by_id.items():
            ent.degree_centrality = round(float(deg.get(eid, 0.0)), 6)
            ent.pagerank = round(float(pr.get(eid, 0.0)), 6)
            updated.append(ent)
        self.db.upsert_entities(updated)

    def stats(self) -> dict[str, Any]:
        num_nodes = self.graph.number_of_nodes()
        num_edges = self.graph.number_of_edges()
        undirected = self.graph.to_undirected()
        components = nx.number_connected_components(undirected) if num_nodes > 0 else 0
        type_counts: dict[str, int] = {}
        for ent in self.entities_by_id.values():
            type_counts[ent.entity_type.value] = type_counts.get(ent.entity_type.value, 0) + 1
        rel_counts: dict[str, int] = {}
        for rel in self.rels_by_id.values():
            rel_counts[rel.relationship_type] = rel_counts.get(rel.relationship_type, 0) + 1

        return {
            "node_count": num_nodes,
            "edge_count": num_edges,
            "connected_components": components,
            "density": round(nx.density(self.graph), 6) if num_nodes > 1 else 0.0,
            "entity_type_counts": type_counts,
            "relationship_type_counts": rel_counts,
            "community_count": len(self.db.list_communities()),
        }

    def filter_entities(
        self,
        search: str = "",
        entity_types: list[EntityType] | None = None,
        community_id: str | None = None,
        doc_ids: list[str] | None = None,
        limit: int = 200,
    ) -> list[EntityRecord]:
        q = search.strip().lower()
        doc_set = set(doc_ids) if doc_ids else None
        results: list[EntityRecord] = []
        for ent in self.entities_by_id.values():
            if entity_types and ent.entity_type not in entity_types:
                continue
            if community_id and ent.community_id != community_id:
                continue
            if doc_set and not (set(ent.source_doc_ids) & doc_set):
                continue
            if q:
                haystack = " ".join([ent.canonical_name, ent.description, *ent.aliases]).lower()
                if q not in haystack:
                    continue
            results.append(ent)
        results.sort(key=lambda e: (-e.pagerank, e.canonical_name))
        return results[:limit]

    def get_neighbors(
        self,
        entity_id: str,
        max_hops: int = 1,
        relationship_types: list[str] | None = None,
        doc_ids: list[str] | None = None,
    ) -> tuple[list[EntityRecord], list[RelationshipRecord]]:
        """Bounded BFS neighbor discovery."""
        if entity_id not in self.graph:
            return [], []
        max_hops = max(1, min(max_hops, 4))
        rel_filter = {r.upper() for r in relationship_types} if relationship_types else None
        doc_set = set(doc_ids) if doc_ids else None

        visited: set[str] = {entity_id}
        queue: deque[tuple[str, int]] = deque([(entity_id, 0)])
        collected_rels: dict[str, RelationshipRecord] = {}

        while queue and len(visited) < self.MAX_TRAVERSAL_NODES:
            curr, depth = queue.popleft()
            if depth >= max_hops:
                continue

            # Outgoing and incoming edges
            incident = list(self.graph.out_edges(curr, keys=True)) + list(self.graph.in_edges(curr, keys=True))
            for u, v, key in incident:
                rel = self.rels_by_id.get(key)
                if not rel:
                    continue
                if rel_filter and rel.relationship_type.upper() not in rel_filter:
                    continue
                if doc_set and not (set(rel.source_doc_ids) & doc_set):
                    continue
                collected_rels[rel.rel_id] = rel
                nxt = v if u == curr else u
                if nxt not in visited and len(visited) < self.MAX_TRAVERSAL_NODES:
                    visited.add(nxt)
                    queue.append((nxt, depth + 1))

        nodes = [self.entities_by_id[eid] for eid in visited if eid in self.entities_by_id]
        return nodes, list(collected_rels.values())

    def shortest_path(
        self,
        source_id: str,
        target_id: str,
        max_hops: int = 4,
        doc_ids: list[str] | None = None,
    ) -> GraphPathEvidence | None:
        """Find shortest path (preferring directed, falling back to undirected) within max_hops."""
        if source_id not in self.graph or target_id not in self.graph:
            return None
        if source_id == target_id:
            ent = self.entities_by_id[source_id]
            return GraphPathEvidence(
                node_ids=[source_id],
                node_names=[ent.canonical_name],
                edge_types=[],
                description=ent.canonical_name,
            )

        doc_set = set(doc_ids) if doc_ids else None
        # Build scoped view if doc_ids provided
        g = self.graph
        if doc_set:
            scoped = nx.MultiDiGraph()
            for eid, ent in self.entities_by_id.items():
                if set(ent.source_doc_ids) & doc_set:
                    scoped.add_node(eid)
            for rid, rel in self.rels_by_id.items():
                if (set(rel.source_doc_ids) & doc_set) and rel.source_entity_id in scoped and rel.target_entity_id in scoped:
                    scoped.add_edge(rel.source_entity_id, rel.target_entity_id, key=rid, relationship_type=rel.relationship_type)
            g = scoped

        if source_id not in g or target_id not in g:
            return None

        path_nodes: list[str] | None = None
        try:
            path_nodes = nx.shortest_path(g, source=source_id, target=target_id)
        except nx.NetworkXNoPath:
            try:
                path_nodes = nx.shortest_path(g.to_undirected(), source=source_id, target=target_id)
            except nx.NetworkXNoPath:
                return None

        if not path_nodes or len(path_nodes) - 1 > max_hops:
            return None

        edge_types: list[str] = []
        parts: list[str] = []
        for i in range(len(path_nodes) - 1):
            u, v = path_nodes[i], path_nodes[i + 1]
            u_name = self.entities_by_id[u].canonical_name
            v_name = self.entities_by_id[v].canonical_name
            edge_data = g.get_edge_data(u, v)
            if edge_data:
                first_edge = next(iter(edge_data.values()))
                rtype = first_edge.get("relationship_type", "RELATED_TO")
                parts.append(f"{u_name} -[{rtype}]-> {v_name}")
            else:
                rev_data = g.get_edge_data(v, u)
                rtype = next(iter(rev_data.values())).get("relationship_type", "RELATED_TO") if rev_data else "RELATED_TO"
                parts.append(f"{u_name} <-[{rtype}]- {v_name}")
            edge_types.append(rtype)

        return GraphPathEvidence(
            node_ids=path_nodes,
            node_names=[self.entities_by_id[n].canonical_name for n in path_nodes],
            edge_types=edge_types,
            description=" | ".join(parts),
        )

    def bounded_multi_hop_paths(
        self,
        seed_entity_ids: list[str],
        max_hops: int = 2,
        max_paths: int = 12,
        doc_ids: list[str] | None = None,
    ) -> list[GraphPathEvidence]:
        """Discover meaningful paths connecting seed entities or expanding bounded neighborhoods."""
        max_hops = max(1, min(max_hops, 4))
        paths: list[GraphPathEvidence] = []
        seen_sigs: set[tuple[str, ...]] = set()

        # Pairwise shortest paths between top seeds
        seeds = [s for s in seed_entity_ids[:6] if s in self.graph]
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                p = self.shortest_path(seeds[i], seeds[j], max_hops=max_hops, doc_ids=doc_ids)
                if p and tuple(p.node_ids) not in seen_sigs:
                    seen_sigs.add(tuple(p.node_ids))
                    paths.append(p)
                    if len(paths) >= max_paths:
                        return paths

        # If fewer than max_paths, expand 1..max_hops from primary seeds
        for s in seeds[:3]:
            nodes, rels = self.get_neighbors(s, max_hops=max_hops, doc_ids=doc_ids)
            for rel in rels[:max_paths]:
                sig = (rel.source_entity_id, rel.target_entity_id, rel.relationship_type)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    paths.append(
                        GraphPathEvidence(
                            node_ids=[rel.source_entity_id, rel.target_entity_id],
                            node_names=[rel.source_name, rel.target_name],
                            edge_types=[rel.relationship_type],
                            description=f"{rel.source_name} -[{rel.relationship_type}]-> {rel.target_name}",
                        )
                    )
                    if len(paths) >= max_paths:
                        return paths

        return paths

    def export_json(self) -> str:
        payload = {
            "stats": self.stats(),
            "nodes": [e.model_dump() for e in self.entities_by_id.values()],
            "edges": [r.model_dump() for r in self.rels_by_id.values()],
        }
        return json.dumps(payload, indent=2)

    def export_graphml(self) -> str:
        """Export a GraphML-safe representation (scalar attributes only)."""
        g_export = nx.MultiDiGraph()
        for eid, ent in self.entities_by_id.items():
            g_export.add_node(
                eid,
                canonical_name=ent.canonical_name,
                entity_type=ent.entity_type.value,
                description=ent.description,
                community_id=ent.community_id or "",
                pagerank=float(ent.pagerank),
                degree_centrality=float(ent.degree_centrality),
            )
        for rid, rel in self.rels_by_id.items():
            if rel.source_entity_id in g_export and rel.target_entity_id in g_export:
                g_export.add_edge(
                    rel.source_entity_id,
                    rel.target_entity_id,
                    key=rid,
                    relationship_type=rel.relationship_type,
                    description=rel.description,
                    is_inferred=bool(rel.is_inferred),
                )
        buf = io.BytesIO()
        nx.write_graphml(g_export, buf)
        return buf.getvalue().decode("utf-8")
