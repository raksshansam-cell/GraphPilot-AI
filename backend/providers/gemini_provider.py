"""Google Gemini API provider implementation."""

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


class GeminiProvider(LLMProvider):
    """Gemini provider targeting gemini-3.5-flash-lite (or configured model)."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.name = "gemini"
        self.model = settings.gemini_model

    def is_configured(self) -> bool:
        return bool(self.settings.gemini_api_key.strip())

    async def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> LLMResponse:
        if not self.is_configured():
            raise ProviderError("Gemini API key is not configured.")

        url = f"{self.BASE_URL}/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": self.settings.gemini_api_key.strip(),
            "Content-Type": "application/json",
        }
        gen_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }

        last_err: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                    resp = await client.post(url, headers=headers, json=payload)

                if resp.status_code in RETRYABLE_STATUS_CODES:
                    retry_after = resp.headers.get("retry-after")
                    if resp.status_code == 429:
                        last_err = ProviderRateLimitError("Gemini rate limit exceeded (429).")
                    else:
                        last_err = ProviderTransientError(
                            f"Gemini transient HTTP {resp.status_code} (model overloaded/unavailable).",
                            status_code=resp.status_code,
                        )
                    if attempt < self.settings.llm_max_retries:
                        await asyncio.sleep(compute_backoff_seconds(attempt, retry_after))
                        continue
                    raise last_err

                if resp.status_code >= 400:
                    msg = redact_secrets(resp.text[:300], self.settings)
                    raise ProviderError(f"Gemini HTTP {resp.status_code}: {msg}", status_code=resp.status_code)

                data = resp.json()
                candidates = data.get("candidates") or []
                if not candidates:
                    raise ProviderError("Gemini returned no candidates.")
                cand = candidates[0]
                parts = (cand.get("content") or {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts).strip()
                finish_reason = cand.get("finishReason") or "STOP"
                truncated = finish_reason.upper() == "MAX_TOKENS"
                return LLMResponse(
                    text=text,
                    provider=self.name,
                    model=self.model,
                    truncated=truncated,
                    finish_reason=finish_reason,
                    usage=data.get("usageMetadata") or {},
                )
            except httpx.TimeoutException as exc:
                last_err = ProviderTimeoutError(f"Gemini request timed out after {self.settings.llm_timeout_seconds}s")
                if attempt < self.settings.llm_max_retries:
                    await asyncio.sleep(compute_backoff_seconds(attempt))
                    continue
                raise last_err from exc
            except httpx.TransportError as exc:
                last_err = ProviderTransientError(redact_secrets(f"Gemini network error: {exc}", self.settings))
                if attempt < self.settings.llm_max_retries:
                    await asyncio.sleep(compute_backoff_seconds(attempt))
                    continue
                raise last_err from exc
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError(redact_secrets(f"Gemini error: {exc}", self.settings)) from exc

        raise last_err or ProviderError("Gemini failed after retries.", retryable=True)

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
