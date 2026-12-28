"""Provider manager with automatic selection, cooldown-aware fallback, and status reporting."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from backend.config import Settings, redact_secrets
from backend.providers.base import LLMProvider, LLMResponse, ProviderError


@dataclass
class ManagedGenerationResult:
    response: LLMResponse
    used_fallback: bool = False
    warnings: list[str] | None = None


class ProviderManager:
    """Routes LLM calls across Groq and Gemini with automatic cooldown-aware fallback."""

    COOLDOWN_SECONDS = 15.0

    def __init__(self, settings: Settings, providers: dict[str, LLMProvider] | None = None) -> None:
        self.settings = settings
        self.providers: dict[str, LLMProvider] = providers or {
            "groq": self._make_groq(settings),
            "gemini": self._make_gemini(settings),
        }
        self._cooldown_until: dict[str, float] = {}

    @staticmethod
    def _make_groq(settings: Settings) -> LLMProvider:
        from backend.providers.groq_provider import GroqProvider

        return GroqProvider(settings)

    @staticmethod
    def _make_gemini(settings: Settings) -> LLMProvider:
        from backend.providers.gemini_provider import GeminiProvider

        return GeminiProvider(settings)

    def any_configured(self) -> bool:
        return any(p.is_configured() for p in self.providers.values())

    def status_summary(self) -> dict[str, Any]:
        now = time.monotonic()
        return {
            name: {
                "configured": p.is_configured(),
                "model": p.model,
                "in_cooldown": self._cooldown_until.get(name, 0.0) > now,
            }
            for name, p in self.providers.items()
        }

    def _ordered_providers(self, requested: str = "auto") -> list[LLMProvider]:
        req = (requested or self.settings.default_provider or "auto").lower()
        if req == "groq":
            base_order = ["groq", "gemini"]
        elif req == "gemini":
            base_order = ["gemini", "groq"]
        else:
            base_order = ["groq", "gemini"]

        now = time.monotonic()
        configured = [self.providers[k] for k in base_order if k in self.providers and self.providers[k].is_configured()]
        # Prefer providers not currently in cooldown, keeping cooldown providers as final fallback
        healthy = [p for p in configured if self._cooldown_until.get(p.name, 0.0) <= now]
        cooling = [p for p in configured if self._cooldown_until.get(p.name, 0.0) > now]
        return healthy + cooling

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        preferred_provider: str = "auto",
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> ManagedGenerationResult:
        candidates = self._ordered_providers(preferred_provider)
        if not candidates:
            raise ProviderError("No LLM provider is configured (GROQ_API_KEY or GEMINI_API_KEY missing).")

        warnings: list[str] = []
        last_error: Exception | None = None
        any_retryable = False
        for idx, provider in enumerate(candidates):
            try:
                res = await provider.generate_text(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
                self._cooldown_until.pop(provider.name, None)
                if res.truncated:
                    warnings.append(f"Provider '{provider.name}' output was truncated (finish_reason={res.finish_reason}).")
                return ManagedGenerationResult(
                    response=res,
                    used_fallback=(idx > 0),
                    warnings=warnings,
                )
            except Exception as exc:
                safe_msg = redact_secrets(str(exc), self.settings)
                warnings.append(f"Provider '{provider.name}' failed: {safe_msg}")
                if isinstance(exc, ProviderError) and exc.retryable:
                    any_retryable = True
                    self._cooldown_until[provider.name] = time.monotonic() + self.COOLDOWN_SECONDS
                last_error = exc

        raise ProviderError(
            f"All configured providers failed. Details: {'; '.join(warnings)}",
            status_code=503 if any_retryable else 502,
            retryable=any_retryable,
        ) from last_error

    async def verify_all(self) -> list[dict[str, Any]]:
        results = []
        for p in self.providers.values():
            results.append(await p.verify_connectivity())
        return results
