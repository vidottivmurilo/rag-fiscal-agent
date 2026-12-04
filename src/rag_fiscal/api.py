from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag_fiscal.graph import build_rag_graph

app = FastAPI(
    title="rag-fiscal-agent",
    version="0.2.0",
    description="API FastAPI com Busca Híbrida (pgvector + tsvector/RRF), LangGraph e Ollama local.",
)

_rag_graph = build_rag_graph()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Pergunta fiscal ou operacional")
    top_k: int = Field(default=4, ge=1, le=10)


class SourceItem(BaseModel):
    source: str
    title: str
    chunk_index: int
    rrf_score: float
    vector_score: float | None = None
    lexical_score: float | None = None
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    context_sufficient: bool
    steps: list[str]
    sources: list[SourceItem]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest) -> QueryResponse:
    result = _rag_graph.invoke({"question": payload.question, "top_k": payload.top_k, "steps": []})
    hits = result.get("hits", [])

    sources = [
        SourceItem(
            source=h.source,
            title=h.title,
            chunk_index=h.chunk_index,
            rrf_score=round(h.rrf_score, 6),
            vector_score=round(h.vector_score, 4) if h.vector_score is not None else None,
            lexical_score=round(h.lexical_score, 4) if h.lexical_score is not None else None,
            excerpt=h.content[:220],
        )
        for h in hits
    ]

    return QueryResponse(
        answer=result.get("answer", ""),
        context_sufficient=bool(result.get("context_sufficient", False)),
        steps=result.get("steps", []),
        sources=sources,
    )
