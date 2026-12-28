"""Text extraction for PDF, DOCX, TXT, Markdown, and CSV with explicit failure reporting."""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader


class ExtractionError(Exception):
    """Raised when a document cannot be extracted or contains no usable text."""


@dataclass
class ExtractedSegment:
    text: str
    page_number: int | None = None
    section_title: str | None = None


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_document_segments(file_path: Path, file_type: str) -> list[ExtractedSegment]:
    """Extract structured text segments from supported file formats."""
    ext = file_type.lower().lstrip(".")
    if not ext.startswith("."):
        ext = f".{ext}"

    if ext == ".pdf":
        return _extract_pdf(file_path)
    if ext == ".docx":
        return _extract_docx(file_path)
    if ext in {".txt"}:
        return _extract_text(file_path)
    if ext in {".md", ".markdown"}:
        return _extract_markdown(file_path)
    if ext == ".csv":
        return _extract_csv(file_path)

    raise ExtractionError(f"Unsupported file format: {file_type}")


def _extract_pdf(file_path: Path) -> list[ExtractedSegment]:
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise ExtractionError(f"Failed to parse PDF: {exc}") from exc

    if len(reader.pages) == 0:
        raise ExtractionError("PDF contains zero pages.")

    segments: list[ExtractedSegment] = []
    total_chars = 0
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = "\n".join(line.strip() for line in raw.splitlines() if line.strip())
        if cleaned:
            total_chars += len(cleaned)
            segments.append(ExtractedSegment(text=cleaned, page_number=idx, section_title=f"Page {idx}"))

    if total_chars < 20:
        raise ExtractionError(
            "Scanned or image-only PDF detected without usable extractable text. "
            "OCR is required before indexing."
        )
    return segments


def _extract_docx(file_path: Path) -> list[ExtractedSegment]:
    try:
        doc = DocxDocument(str(file_path))
    except Exception as exc:
        raise ExtractionError(f"Failed to parse DOCX: {exc}") from exc

    segments: list[ExtractedSegment] = []
    current_section: str | None = None
    buffer: list[str] = []

    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name:
            if buffer:
                segments.append(ExtractedSegment(text="\n".join(buffer), section_title=current_section))
                buffer = []
            current_section = txt
        else:
            buffer.append(txt)

    if buffer:
        segments.append(ExtractedSegment(text="\n".join(buffer), section_title=current_section))

    # Also include tables if present
    for t_idx, table in enumerate(doc.tables, start=1):
        rows_txt = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows_txt.append(" | ".join(cells))
        if rows_txt:
            segments.append(
                ExtractedSegment(
                    text="\n".join(rows_txt),
                    section_title=f"Table {t_idx}",
                )
            )

    if not segments or sum(len(s.text.strip()) for s in segments) == 0:
        raise ExtractionError("DOCX file contains no usable text.")
    return segments


def _extract_text(file_path: Path) -> list[ExtractedSegment]:
    try:
        raw = file_path.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError:
        raw = file_path.read_text(encoding="latin-1", errors="replace")
    cleaned = raw.strip()
    if not cleaned:
        raise ExtractionError("Text file is empty.")
    return [ExtractedSegment(text=cleaned, section_title="Document Body")]


def _extract_markdown(file_path: Path) -> list[ExtractedSegment]:
    try:
        raw = file_path.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError:
        raw = file_path.read_text(encoding="latin-1", errors="replace")

    if not raw.strip():
        raise ExtractionError("Markdown file is empty.")

    heading_re = re.compile(r"^(#{1,6})\s+(.+)$")
    segments: list[ExtractedSegment] = []
    current_section: str | None = None
    buffer: list[str] = []

    for line in raw.splitlines():
        m = heading_re.match(line.strip())
        if m:
            if buffer and "\n".join(buffer).strip():
                segments.append(ExtractedSegment(text="\n".join(buffer).strip(), section_title=current_section))
                buffer = []
            current_section = m.group(2).strip()
            buffer.append(line)
        else:
            buffer.append(line)

    if buffer and "\n".join(buffer).strip():
        segments.append(ExtractedSegment(text="\n".join(buffer).strip(), section_title=current_section))

    if not segments:
        raise ExtractionError("Markdown file contains no usable text.")
    return segments


def _extract_csv(file_path: Path) -> list[ExtractedSegment]:
    try:
        raw = file_path.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError:
        raw = file_path.read_text(encoding="latin-1", errors="replace")

    if not raw.strip():
        raise ExtractionError("CSV file is empty.")

    reader = csv.reader(io.StringIO(raw))
    rows = list(reader)
    if len(rows) < 2:
        raise ExtractionError("CSV file must contain a header and at least one data row.")

    headers = [h.strip() for h in rows[0]]
    lines: list[str] = []
    for idx, row in enumerate(rows[1:], start=1):
        if not any(cell.strip() for cell in row):
            continue
        pairs = [f"{headers[i] if i < len(headers) else f'col_{i}'}: {val.strip()}" for i, val in enumerate(row)]
        lines.append(f"Row {idx} — " + "; ".join(pairs))

    if not lines:
        raise ExtractionError("CSV file contains no non-empty rows.")

    return [ExtractedSegment(text="\n".join(lines), section_title="CSV Records")]
