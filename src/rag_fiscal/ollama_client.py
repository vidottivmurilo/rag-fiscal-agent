from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from rag_fiscal.config import settings


@dataclass(frozen=True, slots=True)
class ChatCompletionResult:
    """Resultado de chat no Ollama incluindo contagem de tokens e latência."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    duration_ms: float


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    """Gera vetores de embedding no Ollama local via endpoint `/api/embed`."""
    if not texts:
        return []

    target_model = model or settings.ollama_embed_model
    url = f"{settings.ollama_base_url.rstrip('/')}/api/embed"

    with httpx.Client(timeout=120.0) as client:
        response = client.post(url, json={"model": target_model, "input": texts})
        response.raise_for_status()
        payload = response.json()

    return payload["embeddings"]


def chat_completion_with_metadata(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.1,
) -> ChatCompletionResult:
    """Executa geração no Ollama via `/api/chat` capturando tokens (`prompt_eval_count`, `eval_count`)."""
    target_model = model or settings.ollama_chat_model
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"

    body = {
        "model": target_model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_ctx": 8192,
        },
    }

    t0 = time.perf_counter()
    with httpx.Client(timeout=180.0) as client:
        response = client.post(url, json=body)
        response.raise_for_status()
        payload = response.json()
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    content = str(payload["message"]["content"]).strip()
    prompt_tokens = int(payload.get("prompt_eval_count") or 0)
    completion_tokens = int(payload.get("eval_count") or 0)

    return ChatCompletionResult(
        content=content,
        model=str(payload.get("model") or target_model),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        duration_ms=duration_ms,
    )


def chat_completion(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.1,
) -> str:
    """Executa geração de resposta no Ollama local via `/api/chat`."""
    return chat_completion_with_metadata(messages, model=model, temperature=temperature).content
