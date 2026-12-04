from dataclasses import dataclass

from rag_fiscal.db import SearchResult, get_connection, lexical_search, vector_search
from rag_fiscal.ollama_client import embed_texts


@dataclass(slots=True)
class HybridSearchHit:
    """Resultado consolidado da busca híbrida com scores individuais e RRF."""

    chunk_id: int
    source: str
    title: str
    chunk_index: int
    content: str
    rrf_score: float
    vector_score: float | None = None
    lexical_score: float | None = None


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


def hybrid_search(query: str, *, limit: int = 5, candidate_pool: int = 15) -> list[HybridSearchHit]:
    """Executa busca híbrida (pgvector + tsvector/GIN) e funde os resultados com RRF."""
    query_vec = embed_texts([query])[0]

    with get_connection() as conn:
        vec_hits = vector_search(conn, query_vec, limit=candidate_pool)
        lex_hits = lexical_search(conn, query, limit=candidate_pool)

    return reciprocal_rank_fusion(vec_hits, lex_hits, limit=limit)
