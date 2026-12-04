import sys
from typing import Any, Self

import pytest
from fastapi.testclient import TestClient

from rag_fiscal import api, reranker, retrieval
from rag_fiscal.benchmark_rerank import compute_hit_and_mrr, compute_percentile
from rag_fiscal.config import settings
from rag_fiscal.db import SearchResult
from rag_fiscal.graph import build_rag_graph
from rag_fiscal.retrieval import HybridSearchHit


class FakeReranker:
    def __init__(self, score_fn=None, *, fail: bool = False) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.score_fn = score_fn or (lambda _q, docs: [float(i) for i in range(len(docs))])
        self.fail = fail

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.calls.append((query, list(documents)))
        if self.fail:
            raise RuntimeError("CrossEncoder indisponível")
        return self.score_fn(query, documents)


def _hit(
    chunk_id: int,
    *,
    content: str = "texto",
    rrf_score: float = 0.02,
    vector_score: float | None = 0.8,
    lexical_score: float | None = 0.4,
) -> HybridSearchHit:
    return HybridSearchHit(
        chunk_id=chunk_id,
        source=f"doc_{chunk_id}.md",
        title=f"Doc {chunk_id}",
        chunk_index=0,
        content=content,
        rrf_score=rrf_score,
        vector_score=vector_score,
        lexical_score=lexical_score,
    )


def test_cross_encoder_is_not_loaded_on_import() -> None:
    assert "sentence_transformers" not in sys.modules
    lazy = reranker.CrossEncoderReranker(model_name="fake/model")
    assert lazy._model is None


def test_rerank_hits_reorders_and_preserves_original_scores() -> None:
    hits = [
        _hit(1, content="primeiro rrf", rrf_score=0.05, vector_score=0.91, lexical_score=0.7),
        _hit(2, content="segundo rrf mais relevante", rrf_score=0.03, vector_score=0.65, lexical_score=None),
        _hit(3, content="terceiro rrf", rrf_score=0.02, vector_score=0.50, lexical_score=0.2),
    ]
    fake = FakeReranker(
        score_fn=lambda _q, docs: [0.15 if "primeiro" in d else (0.98 if "mais relevante" in d else 0.40) for d in docs]
    )

    reranked = reranker.rerank_hits("minha pergunta", hits, limit=2, reranker=fake)

    assert [h.chunk_id for h in reranked] == [2, 3]
    assert reranked[0].rerank_score == 0.98
    assert reranked[0].vector_score == 0.65
    assert reranked[0].lexical_score is None
    assert reranked[0].rrf_score == 0.03
    assert hits[0].rerank_score is None  # não muta lista original


def test_rerank_hits_edge_cases() -> None:
    fake = FakeReranker()
    sample = [_hit(1), _hit(2)]

    assert reranker.rerank_hits("query", [], limit=4, reranker=fake) == []
    assert reranker.rerank_hits("query", sample, limit=0, reranker=fake) == []
    blank_res = reranker.rerank_hits("   ", sample, limit=1, reranker=fake)
    assert len(blank_res) == 1
    assert blank_res[0].chunk_id == 1
    assert fake.calls == []


def test_hybrid_search_with_timings_pulls_top_20_and_supports_disable(monkeypatch) -> None:
    vec_docs = [
        SearchResult(
            chunk_id=i,
            source=f"doc_{i}.md",
            title=f"Doc {i}",
            chunk_index=0,
            content=f"conteudo {i}",
            score=0.9 - i * 0.01,
        )
        for i in range(1, 26)
    ]

    class DummyConn:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    captured_limits: list[int] = []

    def fake_vector(_conn: Any, _vec: list[float], limit: int = 10) -> list[SearchResult]:
        captured_limits.append(limit)
        return vec_docs[:limit]

    def fake_lexical(_conn: Any, _q: str, limit: int = 10) -> list[SearchResult]:
        captured_limits.append(limit)
        return []

    monkeypatch.setattr(retrieval, "embed_texts", lambda _texts: [[0.1] * 4])
    monkeypatch.setattr(retrieval, "get_connection", lambda: DummyConn())
    monkeypatch.setattr(retrieval, "vector_search", fake_vector)
    monkeypatch.setattr(retrieval, "lexical_search", fake_lexical)

    fake = FakeReranker(score_fn=lambda _q, docs: [float(idx) for idx in range(len(docs))])

    with_rerank = retrieval.hybrid_search_with_timings(
        "pergunta fiscal",
        limit=4,
        candidate_pool=20,
        use_rerank=True,
        reranker=fake,
    )
    assert captured_limits == [20, 20]
    assert len(fake.calls[0][1]) == 20
    assert len(with_rerank.hits) == 4
    assert with_rerank.hits[0].chunk_id == 20
    assert with_rerank.hits[0].rerank_score == 19.0
    assert with_rerank.retrieval_ms >= 0.0
    assert with_rerank.rerank_ms >= 0.0

    without_rerank = retrieval.hybrid_search_with_timings(
        "pergunta fiscal",
        limit=4,
        candidate_pool=20,
        use_rerank=False,
        reranker=fake,
    )
    assert len(without_rerank.hits) == 4
    assert [h.chunk_id for h in without_rerank.hits] == [1, 2, 3, 4]
    assert all(h.rerank_score is None for h in without_rerank.hits)
    assert without_rerank.rerank_ms == 0.0


def test_hybrid_search_rerank_error_respects_fallback_flag(monkeypatch) -> None:
    class DummyConn:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    vec_docs = [
        SearchResult(
            chunk_id=1,
            source="doc_1.md",
            title="Doc 1",
            chunk_index=0,
            content="conteudo 1",
            score=0.85,
        )
    ]
    monkeypatch.setattr(retrieval, "embed_texts", lambda _texts: [[0.1] * 4])
    monkeypatch.setattr(retrieval, "get_connection", lambda: DummyConn())
    monkeypatch.setattr(retrieval, "vector_search", lambda _c, _v, limit=10: vec_docs)
    monkeypatch.setattr(retrieval, "lexical_search", lambda _c, _q, limit=10: [])

    failing = FakeReranker(fail=True)

    monkeypatch.setattr(settings, "rerank_fallback_to_rrf", False)
    with pytest.raises(RuntimeError, match="CrossEncoder indisponível"):
        retrieval.hybrid_search("pergunta", limit=2, use_rerank=True, reranker=failing)

    monkeypatch.setattr(settings, "rerank_fallback_to_rrf", True)
    fallback_hits = retrieval.hybrid_search("pergunta", limit=2, use_rerank=True, reranker=failing)
    assert len(fallback_hits) == 1
    assert fallback_hits[0].rerank_score is None


def test_api_query_exposes_optional_rerank_score(monkeypatch) -> None:
    hit = _hit(7, content="Saca-pinos K-94 em 142 bar.", vector_score=0.82, lexical_score=0.5)
    hit.rerank_score = 0.91234
    fake_graph = build_rag_graph(
        retriever=lambda _q, _k: [hit],
        llm_fn=lambda _msgs: "Use K-94 [doc_7.md#0].",
    )
    monkeypatch.setattr(api, "_rag_graph", fake_graph)

    client = TestClient(api.app)
    resp = client.post("/query", json={"question": "Como sacar o pino?", "top_k": 3})
    assert resp.status_code == 200
    src = resp.json()["sources"][0]
    assert src["rerank_score"] == 0.9123


def test_benchmark_metrics_helpers() -> None:
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert compute_percentile([10.0], 95) == 10.0
    hit4, mrr4 = compute_hit_and_mrr([1, 2, 5, None], k=4)
    assert hit4 == 0.5
    assert mrr4 == pytest.approx((1.0 + 0.5) / 4.0)
