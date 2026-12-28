"""Tests for document extraction, chunking, validation, and path traversal prevention."""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document as DocxDocument
from fastapi import HTTPException

from backend.ingestion.chunker import chunk_segments
from backend.ingestion.extractors import ExtractionError, compute_sha256, extract_document_segments
from backend.security import ensure_within_directory, sanitize_filename


def test_markdown_and_csv_extraction_and_chunking(tmp_path: Path) -> None:
    md_file = tmp_path / "architecture.md"
    md_file.write_text("# Overview\nAetherWorks runs PulseStream.\n\n## Storage\nUses PostgreSQL.", encoding="utf-8")
    segs = extract_document_segments(md_file, ".md")
    assert len(segs) == 2
    assert segs[0].section_title == "Overview"
    assert segs[1].section_title == "Storage"

    chunks = chunk_segments("doc_1", "architecture.md", segs, chunk_size=250, chunk_overlap=30)
    assert len(chunks) >= 2
    assert all(c.doc_id == "doc_1" and c.filename == "architecture.md" for c in chunks)

    csv_file = tmp_path / "deps.csv"
    csv_file.write_text("project,tech\nHelios,Kafka\n", encoding="utf-8")
    csv_segs = extract_document_segments(csv_file, ".csv")
    assert "Helios" in csv_segs[0].text and "Kafka" in csv_segs[0].text


def test_docx_extraction(tmp_path: Path) -> None:
    docx_path = tmp_path / "sample.docx"
    d = DocxDocument()
    d.add_heading("Policy", level=1)
    d.add_paragraph("Zero-Trust Access Policy governs Auth Service.")
    d.save(str(docx_path))

    segs = extract_document_segments(docx_path, ".docx")
    assert len(segs) == 1
    assert segs[0].section_title == "Policy"
    assert "Zero-Trust Access Policy" in segs[0].text


def test_empty_and_unsupported_file_rejection(tmp_path: Path) -> None:
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n ", encoding="utf-8")
    with pytest.raises(ExtractionError):
        extract_document_segments(empty_txt, ".txt")

    with pytest.raises(ExtractionError):
        extract_document_segments(empty_txt, ".exe")


def test_scanned_pdf_rejection(tmp_path: Path) -> None:
    # Minimal valid 1-page blank PDF without text stream
    blank_pdf = tmp_path / "scanned.pdf"
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(blank_pdf, "wb") as f:
        writer.write(f)

    with pytest.raises(ExtractionError, match="Scanned or image-only PDF"):
        extract_document_segments(blank_pdf, ".pdf")


def test_path_traversal_and_filename_sanitization(tmp_path: Path) -> None:
    with pytest.raises(HTTPException):
        sanitize_filename("../../evil.exe")

    safe_stored, clean_display = sanitize_filename("../../notes.md")
    assert clean_display == "notes.md"
    assert safe_stored.endswith(".md")

    with pytest.raises(HTTPException):
        ensure_within_directory(tmp_path, tmp_path.parent / "outside.txt")


def test_sha256_deduplication_hash() -> None:
    assert compute_sha256(b"hello") == compute_sha256(b"hello")
    assert compute_sha256(b"hello") != compute_sha256(b"world")
