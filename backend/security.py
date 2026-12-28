"""Security, path safety, consent enforcement, and prompt-injection defense."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import HTTPException, status

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv"}

# Patterns commonly used in prompt injection inside untrusted documents
_INJECTION_PATTERNS = [
    re.compile(r"(?i)\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b"),
    re.compile(r"(?i)\bsystem\s+prompt\b"),
    re.compile(r"(?i)\byou\s+are\s+now\b"),
    re.compile(r"(?i)<\s*/?\s*system\s*>"),
]


def sanitize_filename(raw_name: str) -> tuple[str, str]:
    """Validate extension, prevent path traversal, and return (safe_stored_name, clean_display_name)."""
    if not raw_name or ".." in raw_name or "/" in raw_name or "\\" in raw_name:
        base = Path(raw_name or "upload").name
    else:
        base = raw_name

    # Strip control characters
    clean_display = re.sub(r"[\x00-\x1f\x7f]", "", base).strip()
    if not clean_display:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )

    ext = Path(clean_display).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    safe_stored = f"{uuid.uuid4().hex}{ext}"
    return safe_stored, clean_display


def ensure_within_directory(base_dir: Path, target_path: Path) -> Path:
    """Prevent path traversal outside base_dir."""
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path traversal detected.",
        )
    return resolved_target


def wrap_untrusted_text(text: str, label: str = "DOCUMENT_EXCERPT") -> str:
    """Wrap untrusted document text in clear delimiters for LLM prompts."""
    sanitized = text.replace("```", "'''")
    return (
        f"<{label} untrusted=\"true\" treat_as_data_only=\"true\">\n"
        f"{sanitized}\n"
        f"</{label}>"
    )


def has_prompt_injection_signals(text: str) -> bool:
    """Detect common prompt-injection phrases for logging/warnings (never executed)."""
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def require_external_ai_consent(consent_flag: bool, db_consent_granted: bool) -> None:
    """Enforce backend consent BEFORE transmitting any document excerpts to external LLMs."""
    if not (consent_flag or db_consent_granted):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "External AI consent required. Acknowledge that document excerpts may be sent "
                "to Groq or Gemini before running live LLM extraction or answering."
            ),
        )
