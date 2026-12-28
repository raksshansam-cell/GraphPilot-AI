"""Configurable text chunker preserving document, page, and section provenance."""

from __future__ import annotations

from backend.ingestion.extractors import ExtractedSegment
from backend.schemas import ChunkRecord


def chunk_segments(
    doc_id: str,
    filename: str,
    segments: list[ExtractedSegment],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[ChunkRecord]:
    """Split extracted segments into overlapping chunks with stable chunk IDs."""
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    chunks: list[ChunkRecord] = []
    chunk_index = 0
    global_offset = 0

    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue

        start = 0
        n = len(text)
        while start < n:
            end = min(start + chunk_size, n)
            # Try to break cleanly at a sentence or whitespace boundary
            if end < n:
                boundary = max(
                    text.rfind("\n", start + chunk_size // 2, end),
                    text.rfind(". ", start + chunk_size // 2, end),
                    text.rfind(" ", start + chunk_size // 2, end),
                )
                if boundary > start:
                    end = boundary + 1

            piece = text[start:end].strip()
            if piece:
                chunk_id = f"{doc_id}_c{chunk_index:04d}"
                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        filename=filename,
                        chunk_index=chunk_index,
                        page_number=seg.page_number,
                        section_title=seg.section_title,
                        text=piece,
                        char_start=global_offset + start,
                        char_end=global_offset + end,
                    )
                )
                chunk_index += 1

            if end >= n:
                break
            next_start = end - chunk_overlap
            start = next_start if next_start > start else end

        global_offset += n + 1

    return chunks
