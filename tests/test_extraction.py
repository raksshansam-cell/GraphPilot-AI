"""Tests for entity/relationship schema validation, resolution, and excerpt grounding."""

from __future__ import annotations

import pytest

from backend.extraction.entity_extractor import (
    extract_entities_from_chunks,
    validate_entity_batch,
)
from backend.extraction.rel_extractor import extract_relationships_from_chunks
from backend.extraction.validator import excerpt_exists_in_text
from backend.providers.manager import ProviderManager
from backend.schemas import ChunkRecord
from tests.conftest import FakeLLMProvider


def test_malformed_json_and_partial_entity_recovery() -> None:
    raw = """```json
    {
      "entities": [
        {"canonical_name": "PulseStream", "entity_type": "Product", "description": "Streaming platform", "aliases": [], "evidence_excerpt": "PulseStream"},
        {"canonical_name": "", "entity_type": "InvalidType", "description": "bad", "evidence_excerpt": "x"}
      ]
    }
    ```"""
    entities, warnings = validate_entity_batch(raw)
    assert len(entities) == 1
    assert entities[0].canonical_name == "PulseStream"
    assert len(warnings) == 1

    with pytest.raises(ValueError):
        validate_entity_batch("not json at all")


def test_excerpt_grounding_check() -> None:
    source = "Maya Lin manages Project Helios for Platform Engineering."
    assert excerpt_exists_in_text("Maya Lin manages Project Helios", source)
    assert not excerpt_exists_in_text("Quantum blockchain database", source)


@pytest.mark.asyncio
async def test_conservative_entity_resolution_and_relationship_validation(temp_settings) -> None:
    pm = ProviderManager(temp_settings, providers={"groq": FakeLLMProvider("groq", "fake")})
    chunks = [
        ChunkRecord(
            chunk_id="c1",
            doc_id="d1",
            filename="nova.md",
            chunk_index=0,
            text="Elena Rostova leads Project Nova. Project Nova uses Apache Flink for streaming.",
        )
    ]
    entities, warnings, _, _, _ = await extract_entities_from_chunks(chunks, pm)
    names = {e.canonical_name for e in entities}
    assert {"Elena Rostova", "Project Nova", "Apache Flink"} <= names

    rels, rel_warnings, _ = await extract_relationships_from_chunks(chunks, entities, pm)
    assert len(rels) == 2
    assert any(r.relationship_type == "MANAGES" and r.source_name == "Elena Rostova" for r in rels)
    assert any(r.relationship_type == "USES" and r.target_name == "Apache Flink" for r in rels)
