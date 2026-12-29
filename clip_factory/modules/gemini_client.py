from __future__ import annotations

import time
from typing import Any, Callable

from google import genai
from google.genai import types

from config import settings


FALLBACK_MODELS: list[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
]


def _model_chain() -> list[str]:
    chain: list[str] = []
    primary = (settings.gemini_model or "").strip()
    if primary:
        chain.append(primary)
    for m in FALLBACK_MODELS:
        if m not in chain:
            chain.append(m)
    return chain


def generate_content_with_fallback(
    *,
    contents: Any,
    config: types.GenerateContentConfig,
    on_retry: Callable[[str], None] | None = None,
):
    """
    Call Gemini `generate_content` with automatic retry + multi-model fallback
    whenever the primary model returns 503 UNAVAILABLE, 429 RESOURCE_EXHAUSTED, or 404.
    """
    client = genai.Client(api_key=settings.gemini_api_key)
    models = _model_chain()
    last_exc: Exception | None = None

    for m_idx, model_name in enumerate(models):
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                is_transient = any(
                    code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "overloaded")
                )
                is_not_found = "404" in msg or "NOT_FOUND" in msg
                if is_not_found:
                    break  # Skip immediately to next fallback model
                if is_transient:
                    if attempt == 0:
                        if on_retry:
                            on_retry(f"{model_name} busy — retrying...")
                        time.sleep(2.0)
                        continue
                    # Move to next fallback model on second transient failure
                    if m_idx < len(models) - 1 and on_retry:
                        on_retry(f"{model_name} busy (503) — switching to {models[m_idx + 1]}...")
                    break
                raise

    raise last_exc or RuntimeError("All Gemini fallback models failed.")
