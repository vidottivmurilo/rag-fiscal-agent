from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from rag_fiscal.config import settings
from rag_fiscal.db import SearchResult, get_connection, lexical_search, vector_search
from rag_fiscal.ollama_client import embed_texts
from rag_fiscal.reranker import RerankerProtocol, rerank_hits

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class HybridSearchHit:
    """Resultado consolidado da busca híbrida com scores individuais, RRF e reranking."""

    chunk_id: int
    source: str
    title: str
    chunk_index: int
    content: str
    rrf_score: float
    vector_score: float | None = None
    lexical_score: float | None = None
    rerank_score: float | None = None


@dataclass(slots=True)
class HybridSearchResult:
    """Resultado da busca híbrida com latências separadas para retrieval e rerank."""

    hits: list[HybridSearchHit]
    retrieval_ms: float
    rerank_ms: float


def reciprocal_rank_fusion(
    vector_results: list[SearchResult],
    lexical_results: list[SearchResult],
    *,
    k: int = 60,
    limit: int = 5,
) -> list[HybridSearchHit]:
    """Combina rankings vetorial e lexical via Reciprocal Rank Fusion (RRF)."""
    if k <= 0:
        raise ValueError("k deve ser maior que zero")
    if limit <= 0:
        return []

    hits_by_id: dict[int, HybridSearchHit] = {}

    for rank, item in enumerate(vector_results, start=1):
        rrf_part = 1.0 / (k + rank)
        hits_by_id[item.chunk_id] = HybridSearchHit(
            chunk_id=item.chunk_id,
            source=item.source,
            title=item.title,
            chunk_index=item.chunk_index,
            content=item.content,
            rrf_score=rrf_part,
            vector_score=item.score,
        )

    for rank, item in enumerate(lexical_results, start=1):
        rrf_part = 1.0 / (k + rank)
        existing = hits_by_id.get(item.chunk_id)
        if existing is None:
            hits_by_id[item.chunk_id] = HybridSearchHit(
                chunk_id=item.chunk_id,
                source=item.source,
                title=item.title,
                chunk_index=item.chunk_index,
                content=item.content,
                rrf_score=rrf_part,
                lexical_score=item.score,
            )
        else:
            existing.rrf_score += rrf_part
            existing.lexical_score = item.score

    ranked = sorted(hits_by_id.values(), key=lambda h: h.rrf_score, reverse=True)
    return ranked[:limit]


def hybrid_search_with_timings(
    query: str,
    *,
    limit: int = 5,
    candidate_pool: int = 20,
    use_rerank: bool | None = None,
    reranker: RerankerProtocol | None = None,
) -> HybridSearchResult:
    """Executa busca híbrida (pgvector + tsvector/RRF) com reranking CrossEncoder opcional."""
    rerank_active = settings.rerank_enabled if use_rerank is None else use_rerank
    effective_pool = max(candidate_pool, limit)

    t_retrieval_start = time.perf_counter()
    query_vec = embed_texts([query])[0]

    with get_connection() as conn:
        vec_hits = vector_search(conn, query_vec, limit=effective_pool)
        lex_hits = lexical_search(conn, query, limit=effective_pool)

    rrf_limit = effective_pool if rerank_active else limit
    rrf_hits = reciprocal_rank_fusion(vec_hits, lex_hits, limit=rrf_limit)
    retrieval_ms = (time.perf_counter() - t_retrieval_start) * 1000.0

    if not rerank_active:
        return HybridSearchResult(
            hits=rrf_hits[:limit],
            retrieval_ms=retrieval_ms,
            rerank_ms=0.0,
        )

    t_rerank_start = time.perf_counter()
    try:
        reranked = rerank_hits(query, rrf_hits, limit=limit, reranker=reranker)
        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0
        return HybridSearchResult(
            hits=reranked,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
        )
    except Exception as exc:
        if settings.rerank_fallback_to_rrf:
            logger.warning("Falha no CrossEncoder (%s); usando fallback RRF.", exc)
            return HybridSearchResult(
                hits=rrf_hits[:limit],
                retrieval_ms=retrieval_ms,
                rerank_ms=0.0,
            )
        logger.error("Erro no CrossEncoder durante reranking: %s", exc)
        raise


def hybrid_search(
    query: str,
    *,
    limit: int = 5,
    candidate_pool: int = 20,
    use_rerank: bool | None = None,
    reranker: RerankerProtocol | None = None,
) -> list[HybridSearchHit]:
    """Executa busca híbrida (pgvector + tsvector/GIN + RRF) e reranking opcional."""
    return hybrid_search_with_timings(
        query,
        limit=limit,
        candidate_pool=candidate_pool,
        use_rerank=use_rerank,
        reranker=reranker,
    ).hits
