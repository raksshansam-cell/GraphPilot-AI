"""Base interfaces, exceptions, and retry/backoff helpers for LLM providers."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class ProviderError(Exception):
    """Base error for LLM provider failures."""

    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class ProviderRateLimitError(ProviderError):
    """Raised when provider returns HTTP 429 or quota exceeded."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=429, retryable=True)


class ProviderTransientError(ProviderError):
    """Raised when provider returns 500/502/503/504 or transient transport failure."""

    def __init__(self, message: str, status_code: int | None = 503) -> None:
        super().__init__(message, status_code=status_code, retryable=True)


class ProviderTimeoutError(ProviderError):
    """Raised when provider request times out."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=504, retryable=True)


def compute_backoff_seconds(
    attempt: int,
    retry_after_header: str | None = None,
    base_delay: float = 1.5,
    max_delay: float = 20.0,
) -> float:
    """Compute bounded exponential backoff with jitter, respecting Retry-After when numeric."""
    if retry_after_header:
        try:
            parsed = float(retry_after_header.strip())
            if parsed > 0:
                return min(max_delay, parsed) + random.uniform(0.05, 0.35)
        except ValueError:
            pass
    exp = min(max_delay, base_delay * (2**attempt))
    jitter = random.uniform(0.1, min(1.0, exp * 0.25))
    return min(max_delay, exp + jitter)


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    truncated: bool = False
    finish_reason: str = "stop"
    usage: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if API credentials are present."""

    @abstractmethod
    async def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Generate a normalized text response."""

    @abstractmethod
    async def verify_connectivity(self) -> dict[str, Any]:
        """Verify live API connectivity without exposing secrets."""
