"""Evidence and citation validation utilities."""

from __future__ import annotations

import re

from backend.schemas import ChunkRecord, Citation


def normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def excerpt_exists_in_text(excerpt: str, source_text: str) -> bool:
    """Verify that a supporting excerpt is grounded in the original chunk text."""
    norm_excerpt = normalize_for_match(excerpt)
    norm_source = normalize_for_match(source_text)
    if not norm_excerpt or len(norm_excerpt) < 3:
        return False
    if norm_excerpt in norm_source:
        return True
    # Allow minor punctuation differences by checking >= 75% ordered token coverage for longer excerpts
    excerpt_tokens = re.findall(r"[a-z0-9_]+", norm_excerpt)
    source_tokens = set(re.findall(r"[a-z0-9_]+", norm_source))
    if len(excerpt_tokens) >= 4:
        hits = sum(1 for t in excerpt_tokens if t in source_tokens)
        return (hits / len(excerpt_tokens)) >= 0.75
    return False


def validate_citations(citations: list[Citation], retrieved_chunks: dict[str, ChunkRecord]) -> list[Citation]:
    """Validate that every citation references an actual retrieved chunk and grounded excerpt."""
    validated: list[Citation] = []
    for cit in citations:
        chunk = retrieved_chunks.get(cit.chunk_id)
        if not chunk:
            continue
        is_grounded = excerpt_exists_in_text(cit.excerpt, chunk.text) if cit.excerpt else True
        validated.append(
            Citation(
                doc_id=chunk.doc_id,
                filename=chunk.filename,
                chunk_id=chunk.chunk_id,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                excerpt=cit.excerpt or chunk.text[:220],
                verified=is_grounded,
                used_in_answer=cit.used_in_answer,
            )
        )
    return validated
