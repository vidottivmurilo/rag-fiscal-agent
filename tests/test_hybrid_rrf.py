import pytest

from rag_fiscal.db import SearchResult
from rag_fiscal.retrieval import reciprocal_rank_fusion


def _hit(chunk_id: int, source: str, score: float) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        source=source,
        title=source,
        chunk_index=0,
        content=f"conteudo {chunk_id}",
        score=score,
    )


def test_rrf_prioritizes_document_appearing_in_both_lists() -> None:
    vec = [_hit(1, "a.md", 0.90), _hit(2, "b.md", 0.85)]
    lex = [_hit(2, "b.md", 12.0), _hit(3, "c.md", 9.0)]

    fused = reciprocal_rank_fusion(vec, lex, k=60, limit=3)

    assert [h.chunk_id for h in fused] == [2, 1, 3]
    assert fused[0].vector_score == 0.85
    assert fused[0].lexical_score == 12.0


def test_rrf_respects_limit_and_validates_k() -> None:
    vec = [_hit(1, "a.md", 0.9), _hit(2, "b.md", 0.8)]
    assert len(reciprocal_rank_fusion(vec, [], limit=1)) == 1
    assert reciprocal_rank_fusion(vec, [], limit=0) == []

    with pytest.raises(ValueError):
        reciprocal_rank_fusion(vec, [], k=0)
