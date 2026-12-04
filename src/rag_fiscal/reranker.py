from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from rag_fiscal.config import settings

if TYPE_CHECKING:
    from rag_fiscal.retrieval import HybridSearchHit


class RerankerProtocol(Protocol):
    """Contrato mínimo para modelos ou fakes de reranking."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Calcula scores de relevância para pares `(query, documento)`."""
        ...


class CrossEncoderReranker:
    """Reranker local baseado em `sentence_transformers.CrossEncoder` com carregamento lazy."""

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        self.model_name = model_name or settings.rerank_model
        self.device = device
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            kwargs = {"device": self.device} if self.device is not None else {}
            self._model = CrossEncoder(self.model_name, **kwargs)
        return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        model = self._get_model()
        pairs = [(query, doc) for doc in documents]
        raw_scores = model.predict(pairs)
        return [float(score) for score in raw_scores]


_DEFAULT_RERANKER: CrossEncoderReranker | None = None


def get_default_reranker() -> CrossEncoderReranker:
    """Retorna instância singleton lazy do CrossEncoder configurada em `settings`."""
    global _DEFAULT_RERANKER
    if _DEFAULT_RERANKER is None or _DEFAULT_RERANKER.model_name != settings.rerank_model:
        _DEFAULT_RERANKER = CrossEncoderReranker(model_name=settings.rerank_model)
    return _DEFAULT_RERANKER


def rerank_hits(
    query: str,
    hits: list[HybridSearchHit],
    *,
    limit: int = 4,
    reranker: RerankerProtocol | None = None,
) -> list[HybridSearchHit]:
    """Reordena `hits` pelo score de CrossEncoder preservando scores vetorial/lexical."""
    if not hits or limit <= 0:
        return []

    if not query.strip():
        return [replace(hit) for hit in hits[:limit]]

    active_reranker = reranker or get_default_reranker()
    scores = active_reranker.score(query, [hit.content for hit in hits])
    if len(scores) != len(hits):
        raise ValueError(
            f"Quantidade de scores ({len(scores)}) difere dos candidatos ({len(hits)})."
        )

    reranked = [
        replace(hit, rerank_score=float(score))
        for hit, score in zip(hits, scores, strict=True)
    ]
    reranked.sort(
        key=lambda item: (
            item.rerank_score if item.rerank_score is not None else float("-inf"),
            item.rrf_score,
        ),
        reverse=True,
    )
    return reranked[:limit]
