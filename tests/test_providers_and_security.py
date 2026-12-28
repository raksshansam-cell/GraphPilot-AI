"""Tests for provider fallback, truncation detection, secret redaction, and consent enforcement."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from backend.config import Settings, redact_secrets
from backend.providers.manager import ProviderManager
from backend.security import require_external_ai_consent
from tests.conftest import FakeLLMProvider


def test_secret_redaction() -> None:
    s = Settings(groq_api_key="gsk_supersecretkey12345", gemini_api_key="AIzaSySecretKey67890")
    msg = "Failed calling with gsk_supersecretkey12345 and AIzaSySecretKey67890"
    redacted = redact_secrets(msg, s)
    assert "gsk_supersecretkey12345" not in redacted
    assert "AIzaSySecretKey67890" not in redacted
    assert "[REDACTED]" in redacted


def test_consent_enforcement() -> None:
    with pytest.raises(HTTPException) as exc:
        require_external_ai_consent(False, False)
    assert exc.value.status_code == 403

    # Should not raise when granted
    require_external_ai_consent(True, False)
    require_external_ai_consent(False, True)


@pytest.mark.asyncio
async def test_provider_fallback_and_truncation_detection(temp_settings) -> None:
    pm = ProviderManager(
        temp_settings,
        providers={
            "groq": FakeLLMProvider("groq", "fake-groq", configured=True, fail=True),
            "gemini": FakeLLMProvider("gemini", "fake-gemini", configured=True, fail=False, truncated=True),
        },
    )
    res = await pm.generate("sys", "usr", preferred_provider="groq")
    assert res.used_fallback is True
    assert res.response.provider == "gemini"
    assert res.response.truncated is True
    assert any("truncated" in w.lower() for w in (res.warnings or []))
