"""Groq API provider implementation using OpenAI-compatible REST endpoint."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from backend.config import Settings, redact_secrets
from backend.providers.base import (
    RETRYABLE_STATUS_CODES,
    LLMProvider,
    LLMResponse,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderTransientError,
    compute_backoff_seconds,
)


class GroqProvider(LLMProvider):
    """Groq provider targeting openai/gpt-oss-20b (or configured model)."""

    BASE_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.name = "groq"
        self.model = settings.groq_model

    def is_configured(self) -> bool:
        return bool(self.settings.groq_api_key.strip())

    async def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> LLMResponse:
        if not self.is_configured():
            raise ProviderError("Groq API key is not configured.")

        headers = {
            "Authorization": f"Bearer {self.settings.groq_api_key.strip()}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                    resp = await client.post(self.BASE_URL, headers=headers, json=payload)

                if resp.status_code in RETRYABLE_STATUS_CODES:
                    retry_after = resp.headers.get("retry-after")
                    if resp.status_code == 429:
                        last_err = ProviderRateLimitError("Groq rate limit exceeded (429).")
                    else:
                        last_err = ProviderTransientError(
                            f"Groq transient HTTP {resp.status_code}.",
                            status_code=resp.status_code,
                        )
                    if attempt < self.settings.llm_max_retries:
                        await asyncio.sleep(compute_backoff_seconds(attempt, retry_after))
                        continue
                    raise last_err

                if resp.status_code >= 400:
                    msg = redact_secrets(resp.text[:300], self.settings)
                    raise ProviderError(f"Groq HTTP {resp.status_code}: {msg}", status_code=resp.status_code)

                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                content = message.get("content") or ""
                finish_reason = choice.get("finish_reason") or "stop"
                truncated = finish_reason == "length"
                return LLMResponse(
                    text=content.strip(),
                    provider=self.name,
                    model=self.model,
                    truncated=truncated,
                    finish_reason=finish_reason,
                    usage=data.get("usage") or {},
                )
            except httpx.TimeoutException as exc:
                last_err = ProviderTimeoutError(f"Groq request timed out after {self.settings.llm_timeout_seconds}s")
                if attempt < self.settings.llm_max_retries:
                    await asyncio.sleep(compute_backoff_seconds(attempt))
                    continue
                raise last_err from exc
            except httpx.TransportError as exc:
                last_err = ProviderTransientError(redact_secrets(f"Groq network error: {exc}", self.settings))
                if attempt < self.settings.llm_max_retries:
                    await asyncio.sleep(compute_backoff_seconds(attempt))
                    continue
                raise last_err from exc
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError(redact_secrets(f"Groq error: {exc}", self.settings)) from exc

        raise last_err or ProviderError("Groq failed after retries.", retryable=True)

    async def verify_connectivity(self) -> dict[str, Any]:
        if not self.is_configured():
            return {"provider": self.name, "model": self.model, "configured": False, "ok": False, "status": "not_configured"}
        try:
            res = await self.generate_text(
                system_prompt="Reply with OK.",
                user_prompt="Health check. Reply with OK.",
                temperature=0.0,
                max_tokens=16,
            )
            return {"provider": self.name, "model": self.model, "configured": True, "ok": bool(res.text), "status": "connected"}
        except Exception as exc:
            return {"provider": self.name, "model": self.model, "configured": True, "ok": False, "status": "error", "error": redact_secrets(str(exc), self.settings)}
