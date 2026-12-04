from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Self

import httpx
import pytest
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel

from rag_fiscal import evals_judge
from rag_fiscal.evals_judge import (
    OllamaDeepEvalLLM,
    build_deepeval_metrics,
    is_safe_abstention,
    load_golden_dataset,
)
from rag_fiscal.graph import build_rag_graph

DOCS_DIR = Path(__file__).resolve().parents[1] / "data" / "docs"


class _JudgeVerdictSchema(BaseModel):
    verdict: str
    score: float


def test_golden_dataset_structure_and_coverage() -> None:
    dataset = load_golden_dataset()
    assert 15 <= len(dataset.cases) <= 20
    assert len(dataset.cases) == 18

    ids = [c.id for c in dataset.cases]
    assert len(set(ids)) == len(ids)

    fiscal_cases = [c for c in dataset.cases if c.category == "fiscal"]
    canary_cases = [c for c in dataset.cases if c.category == "canary"]
    abstention_cases = [c for c in dataset.cases if c.category == "abstention"]

    assert len(fiscal_cases) >= 10
    assert len(canary_cases) >= 4
    assert len(abstention_cases) >= 2

    all_sources = {src for c in dataset.cases for src in c.expected_sources}
    assert "11_politica_interna_empresa_ficticia.md" in all_sources
    assert "12_manual_pino_coquilho_guindaste_zulaine.md" in all_sources

    existing_docs = {p.name for p in DOCS_DIR.glob("*.md")}
    assert all_sources <= existing_docs

    all_canary_text = " ".join(
        f"{c.question} {c.expected_answer}" for c in canary_cases
    ).lower()
    assert "pato dourado" in all_canary_text
    assert "zulaine" in all_canary_text


def test_ollama_deepeval_llm_schema_sanitization_and_retry(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []
    responses = [
        "<think>pensando...</think>\n```json\n{invalid json}\n```",
        "<think>ok</think>\n```json\n{\"verdict\": \"yes\", \"score\": 0.95}\n```",
    ]

    class FakeHttpClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def post(self, url: str, *, json: dict[str, Any]) -> Any:
            calls.append({"url": url, "json": json})
            content = responses.pop(0)
            req = httpx.Request("POST", url)
            return httpx.Response(200, request=req, json={"message": {"content": content}})

    monkeypatch.setattr(evals_judge.httpx, "Client", FakeHttpClient)

    judge = OllamaDeepEvalLLM(
        model_name="qwen3:8b",
        base_url="http://localhost:11434",
        max_parse_retries=1,
    )
    assert judge.get_model_name() == "ollama:qwen3:8b"

    parsed = judge.generate("Avalie", schema=_JudgeVerdictSchema)
    assert isinstance(parsed, _JudgeVerdictSchema)
    assert parsed.verdict == "yes"
    assert parsed.score == 0.95
    assert len(calls) == 2
    assert calls[0]["json"]["think"] is False
    assert calls[0]["json"]["options"]["temperature"] == 0.0
    assert calls[0]["json"]["options"]["seed"] == 42
    assert "properties" in calls[0]["json"]["format"]

    # Sem schema retorna string sanitizada e a_generate também funciona
    responses.append("<think>raciocinio</think>\n```json\n{\"ok\": true}\n```")
    plain = asyncio.run(judge.a_generate("Retorne JSON"))
    assert json.loads(str(plain)) == {"ok": True}

    assert is_safe_abstention(False, "") is True
    assert is_safe_abstention(True, "Não encontrou evidência documental suficiente.") is True
    assert is_safe_abstention(True, "A alíquota é 15%.") is False


@pytest.mark.evals
def test_deepeval_live_with_local_ollama_without_openai(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    dataset = load_golden_dataset()

    sample_fiscal = next(c for c in dataset.cases if c.id == "eval-01")
    sample_canary = next(c for c in dataset.cases if c.id == "eval-15")
    sample_abstention = next(c for c in dataset.cases if c.category == "abstention")

    graph = build_rag_graph(prompt_version="v2")
    judge = OllamaDeepEvalLLM()
    faithfulness, answer_relevancy, contextual_precision = build_deepeval_metrics(judge)

    for case in (sample_fiscal, sample_canary):
        out = graph.invoke({"question": case.question, "top_k": 4, "steps": []})
        assert out["context_sufficient"] is True
        retrieval_context = [h.content for h in out["hits"]]
        assert len(retrieval_context) > 0

        test_case = LLMTestCase(
            input=case.question,
            actual_output=out["answer"],
            expected_output=case.expected_answer,
            retrieval_context=retrieval_context,
        )
        for metric in (faithfulness, answer_relevancy, contextual_precision):
            score = metric.measure(test_case)
            assert 0.0 <= float(score) <= 1.0

    # Caso abstention avaliado separadamente sem quebrar métricas que exigem retrieval_context
    abstention_out = graph.invoke({"question": sample_abstention.question, "top_k": 4, "steps": []})
    assert is_safe_abstention(
        bool(abstention_out.get("context_sufficient")),
        str(abstention_out.get("answer", "")),
    )
