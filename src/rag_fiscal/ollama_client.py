import httpx

from rag_fiscal.config import settings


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


def chat_completion(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.1,
) -> str:
    """Executa geração de resposta no Ollama local via `/api/chat`."""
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

    with httpx.Client(timeout=180.0) as client:
        response = client.post(url, json=body)
        response.raise_for_status()
        payload = response.json()

    return str(payload["message"]["content"]).strip()
