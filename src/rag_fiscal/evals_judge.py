from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

import httpx
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    FaithfulnessMetric,
)
from deepeval.models.base_model import DeepEvalBaseLLM
from pydantic import BaseModel, Field, ValidationError

from rag_fiscal.config import settings

DEFAULT_GOLDEN_DATASET_PATH = Path(__file__).resolve().parents[2] / "evals" / "golden_dataset.json"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_ABSTENTION_MARKERS = (
    "não encontrei evidência",
    "nao encontrei evidencia",
    "não encontrou evidência",
    "nao encontrou evidencia",
    "não foi encontrada evidência",
    "nao foi encontrada evidencia",
    "não há evidência",
    "nao ha evidencia",
    "não há base documental",
    "nao ha base documental",
    "não possui base",
    "não consta nos documentos",
    "não menciona",
    "nao menciona",
    "sem evidência suficiente",
    "sem evidencia suficiente",
    "evidência documental suficiente",
    "evidencia documental suficiente",
)


def is_safe_abstention(context_sufficient: bool, answer: str) -> bool:
    """Verifica se o sistema recusou com segurança (por context_sufficient=False ou recusa explícita)."""
    if not context_sufficient:
        return True
    lowered = answer.lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


class GoldenCase(BaseModel):
    """Caso do golden dataset para avaliação RAG e DeepEval."""

    id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    expected_answer: str = Field(..., min_length=1)
    expected_sources: list[str]
    ground_truth_contexts: list[str]


class GoldenDataset(BaseModel):
    """Schema raiz do arquivo `evals/golden_dataset.json`."""

    version: str = Field(..., min_length=1)
    cases: list[GoldenCase]


def load_golden_dataset(path: Path | None = None) -> GoldenDataset:
    """Carrega e valida o golden dataset a partir do JSON canônico."""
    target = path or DEFAULT_GOLDEN_DATASET_PATH
    raw = target.read_text(encoding="utf-8")
    return GoldenDataset.model_validate_json(raw)


def sanitize_json_output(raw_text: str) -> str:
    """Remove blocos `<think>...</think>` e cercas Markdown para parsing JSON estável."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    if cleaned.startswith(("{", "[")):
        return cleaned

    start_obj = cleaned.find("{")
    end_obj = cleaned.rfind("}")
    if start_obj != -1 and end_obj > start_obj:
        return cleaned[start_obj : end_obj + 1]
    return cleaned


class OllamaDeepEvalLLM(DeepEvalBaseLLM):
    """Adaptador de LLM local (Ollama `/api/chat`) compatível com DeepEval >= 2.0 sem OpenAI."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        base_url: str | None = None,
        timeout_seconds: float = 180.0,
        max_parse_retries: int = 1,
    ) -> None:
        self.model_name = model_name or settings.ollama_chat_model
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_parse_retries = max_parse_retries
        self._semaphores: dict[int, asyncio.Semaphore] = {}
        super().__init__(model=self.model_name)

    def load_model(self) -> str:
        return self.model_name

    def get_model_name(self) -> str:
        return f"ollama:{self.model_name}"

    def supports_structured_outputs(self) -> bool:
        return True

    def supports_json_mode(self) -> bool:
        return True

    def _get_loop_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        sem = self._semaphores.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(1)
            self._semaphores[loop_id] = sem
        return sem

    def _request_chat(self, prompt: str, schema: type[BaseModel] | None = None) -> str:
        url = f"{self.base_url}/api/chat"
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.0,
                "seed": 42,
                "num_ctx": 8192,
            },
        }
        if schema is not None:
            try:
                body["format"] = schema.model_json_schema()
            except (AttributeError, TypeError, ValueError):
                body["format"] = "json"

        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(url, json=body)
            if response.status_code == 400 and schema is not None and body.get("format") != "json":
                body["format"] = "json"
                response = client.post(url, json=body)
            response.raise_for_status()
            payload = response.json()

        return str(payload["message"]["content"])

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> str | BaseModel:
        if schema is None:
            raw = self._request_chat(prompt, schema=None)
            return sanitize_json_output(raw)

        last_exc: Exception | None = None
        for attempt in range(self.max_parse_retries + 1):
            effective_prompt = (
                prompt
                if attempt == 0
                else (
                    f"{prompt}\n\nIMPORTANTE: responda EXCLUSIVAMENTE com JSON válido "
                    f"conforme o schema solicitado."
                )
            )
            raw = self._request_chat(effective_prompt, schema=schema)
            cleaned = sanitize_json_output(raw)
            try:
                return schema.model_validate_json(cleaned)
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_exc = exc

        raise ValueError(
            f"Falha ao validar saída JSON do juiz Ollama para {schema.__name__}: {last_exc}"
        ) from last_exc

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> str | BaseModel:
        sem = self._get_loop_semaphore()
        async with sem:
            return await asyncio.to_thread(self.generate, prompt, schema)


def build_deepeval_metrics(
    judge: DeepEvalBaseLLM,
    *,
    threshold: float = 0.5,
) -> tuple[FaithfulnessMetric, AnswerRelevancyMetric, ContextualPrecisionMetric]:
    """Instancia métricas DeepEval configuradas para juiz local síncrono (sem OpenAI)."""
    faithfulness = FaithfulnessMetric(
        threshold=threshold,
        model=judge,
        include_reason=True,
        async_mode=False,
    )
    answer_relevancy = AnswerRelevancyMetric(
        threshold=threshold,
        model=judge,
        include_reason=True,
        async_mode=False,
    )
    contextual_precision = ContextualPrecisionMetric(
        threshold=threshold,
        model=judge,
        include_reason=True,
        async_mode=False,
    )
    return faithfulness, answer_relevancy, contextual_precision
