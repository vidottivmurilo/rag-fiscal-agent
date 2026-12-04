from __future__ import annotations

from typing import Any, Self

import httpx
from fastapi.testclient import TestClient

from rag_fiscal import api, observability, ollama_client
from rag_fiscal import graph as graph_mod
from rag_fiscal.config import settings
from rag_fiscal.graph import build_rag_graph
from rag_fiscal.observability import NullTraceManager, RagTraceManager, create_trace_manager
from rag_fiscal.retrieval import HybridSearchHit, HybridSearchResult


class FakeTraceHandle:
    def __init__(self, trace_id: str, name: str, **kwargs: Any) -> None:
        self.id = trace_id
        self.name = name
        self.kwargs = kwargs
        self.spans: list[dict[str, Any]] = []
        self.generations: list[dict[str, Any]] = []
        self.updated: dict[str, Any] | None = None

    def span(self, **kwargs: Any) -> None:
        self.spans.append(kwargs)

    def generation(self, **kwargs: Any) -> None:
        self.generations.append(kwargs)

    def update(self, **kwargs: Any) -> None:
        self.updated = kwargs


class FakeLangfuseClient:
    def __init__(self, *, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.traces: list[FakeTraceHandle] = []
        self.flushed = 0

    def trace(self, **kwargs: Any) -> FakeTraceHandle:
        if self.fail_on == "trace":
            raise ConnectionError("Langfuse offline")
        trace_id = str(kwargs.pop("id", "trace-1"))
        name = str(kwargs.pop("name", "rag-query"))
        handle = FakeTraceHandle(trace_id=trace_id, name=name, **kwargs)
        self.traces.append(handle)
        return handle

    def flush(self) -> None:
        self.flushed += 1
        if self.fail_on == "flush":
            raise TimeoutError("Langfuse flush timeout")


def test_chat_completion_with_metadata_extracts_tokens(monkeypatch) -> None:
    class FakeHttpClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def post(self, url: str, *, json: dict[str, Any]) -> Any:
            req = httpx.Request("POST", url)
            return httpx.Response(
                200,
                request=req,
                json={
                    "model": json["model"],
                    "message": {"content": " Resposta fiscal "},
                    "prompt_eval_count": 120,
                    "eval_count": 45,
                },
            )

    monkeypatch.setattr(ollama_client.httpx, "Client", FakeHttpClient)

    meta = ollama_client.chat_completion_with_metadata([{"role": "user", "content": "oi"}])
    assert meta.content == "Resposta fiscal"
    assert meta.prompt_tokens == 120
    assert meta.completion_tokens == 45
    assert meta.duration_ms >= 0.0
    assert ollama_client.chat_completion([{"role": "user", "content": "oi"}]) == "Resposta fiscal"


def test_create_trace_manager_disabled_returns_null(monkeypatch) -> None:
    monkeypatch.setattr(settings, "langfuse_enabled", False)
    mgr = create_trace_manager(question="oi", top_k=4, prompt_version="v2")
    assert isinstance(mgr, NullTraceManager)
    assert mgr.trace_id is None


def test_graph_records_node_spans_rerank_timings_and_tokens(monkeypatch) -> None:
    fake_client = FakeLangfuseClient()
    hit = HybridSearchHit(
        chunk_id=1,
        source="05_retencao_irrf_csrf.md",
        title="IRRF/CSRF",
        chunk_index=0,
        content="IRRF 1,5% DARF 1708 e CSRF 4,65% DARF 5952.",
        rrf_score=0.04,
        vector_score=0.88,
        lexical_score=0.5,
        rerank_score=0.95,
    )
    monkeypatch.setattr(
        graph_mod,
        "hybrid_search_with_timings",
        lambda _q, limit=4: HybridSearchResult(hits=[hit], retrieval_ms=12.5, rerank_ms=34.2),
    )
    monkeypatch.setattr(
        graph_mod,
        "chat_completion_with_metadata",
        lambda _msgs: ollama_client.ChatCompletionResult(
            content="IRRF R$ 150,00 [05_retencao_irrf_csrf.md#0].",
            model="qwen3:8b",
            prompt_tokens=210,
            completion_tokens=38,
            duration_ms=55.0,
        ),
    )

    graph = build_rag_graph(
        prompt_version="v2",
        trace_factory=lambda **kw: RagTraceManager(client=fake_client, **kw),
    )
    out = graph.invoke(
        {
            "question": "Calcule as retenções PJ para consultoria de R$ 10.000,00.",
            "top_k": 4,
            "steps": [],
        }
    )

    assert out["steps"] == ["guardrail", "retrieve", "grade_context", "tool_call", "generate"]
    assert out["trace_id"] is not None
    assert out["node_timings"]["retrieval_ms"] == 12.5
    assert out["node_timings"]["rerank_ms"] == 34.2
    assert fake_client.flushed == 1

    trace = fake_client.traces[0]
    span_names = [s["name"] for s in trace.spans]
    assert span_names == [
        "guardrail",
        "retrieve",
        "hybrid-retrieval",
        "cross-encoder-rerank",
        "grade_context",
        "tool_call",
    ]
    assert len(trace.generations) == 1
    gen = trace.generations[0]
    assert gen["name"] == "generate"
    assert gen["model"] == "qwen3:8b"
    assert gen["usage"] == {"input": 210, "output": 38, "total": 248}
    assert trace.updated is not None


def test_observability_fail_safe_when_langfuse_offline_and_api_response(monkeypatch) -> None:
    broken_client = FakeLangfuseClient(fail_on="trace")
    hit = HybridSearchHit(
        chunk_id=2,
        source="12_manual_pino_coquilho_guindaste_zulaine.md",
        title="Zulaine",
        chunk_index=1,
        content="Saca-pinos K-94 em 142 bar.",
        rrf_score=0.03,
        vector_score=0.80,
        lexical_score=0.4,
    )

    graph = build_rag_graph(
        retriever=lambda _q, _k: [hit],
        llm_fn=lambda _msgs: "Use K-94 em 142 bar [12_manual_pino_coquilho_guindaste_zulaine.md#1].",
        trace_factory=lambda **kw: RagTraceManager(client=broken_client, **kw),
    )
    monkeypatch.setattr(api, "_rag_graph", graph)

    client = TestClient(api.app)
    resp = client.post("/query", json={"question": "Como sacar o pino do coquilho?", "top_k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["trace_id"] is None
    assert "retrieval_ms" in body["timings_ms"]
    assert body["steps"] == ["guardrail", "retrieve", "grade_context", "generate"]

    # Também valida trace_id populado quando Langfuse está saudável
    ok_client = FakeLangfuseClient()
    healthy_graph = build_rag_graph(
        retriever=lambda _q, _k: [hit],
        llm_fn=lambda _msgs: "Use K-94 em 142 bar [12_manual_pino_coquilho_guindaste_zulaine.md#1].",
        trace_factory=lambda **kw: RagTraceManager(client=ok_client, **kw),
    )
    monkeypatch.setattr(api, "_rag_graph", healthy_graph)
    resp_ok = client.post("/query", json={"question": "Como sacar o pino do coquilho?", "top_k": 3})
    assert resp_ok.status_code == 200
    assert resp_ok.json()["trace_id"] == ok_client.traces[0].id
    assert ok_client.flushed == 1

    # Também não falha se flush() levantar TimeoutError
    monkeypatch.setattr(observability, "_WARNED_ONCE", False)
    flush_fail_graph = build_rag_graph(
        retriever=lambda _q, _k: [hit],
        llm_fn=lambda _msgs: "Ok",
        trace_factory=lambda **kw: RagTraceManager(
            client=FakeLangfuseClient(fail_on="flush"), **kw
        ),
    )
    out = flush_fail_graph.invoke({"question": "Como sacar o pino?", "steps": []})
    assert out["answer"] == "Ok"
