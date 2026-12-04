import hashlib
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag_fiscal import aws_clients
from rag_fiscal.aws_clients import DocumentIngestEvent
from rag_fiscal.config import settings
from rag_fiscal.graph import build_rag_graph
from rag_fiscal.ingest import extract_title

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_UPLOAD_EXTENSIONS = {".md", ".txt"}

app = FastAPI(
    title="rag-fiscal-agent",
    version="0.2.0",
    description="API FastAPI com Busca Híbrida (pgvector + tsvector/RRF), LangGraph e Ollama local.",
)

_rag_graph = build_rag_graph()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Pergunta fiscal ou operacional")
    top_k: int = Field(default=4, ge=1, le=10)
    prompt_version: Literal["v1", "v2"] | None = None


class SourceItem(BaseModel):
    source: str
    title: str
    chunk_index: int
    rrf_score: float
    vector_score: float | None = None
    lexical_score: float | None = None
    rerank_score: float | None = None
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    context_sufficient: bool
    steps: list[str]
    sources: list[SourceItem]
    prompt_version: str = "v2"
    tool_used: str | None = None
    requery_count: int = 0
    trace_id: str | None = None
    timings_ms: dict[str, float] | None = None


class DocumentUploadResponse(BaseModel):
    status: str = "queued"
    event_id: str
    source: str
    title: str
    content_hash: str
    s3_bucket: str
    s3_key: str
    sqs_message_id: str


def _sanitize_upload_filename(filename: str | None) -> str:
    raw_name = (filename or "").replace("\\", "/").split("/")[-1]
    source = Path(raw_name).name.strip()
    if not source or source in {".", ".."}:
        raise HTTPException(status_code=400, detail="Nome de arquivo inválido.")
    return source


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest) -> QueryResponse:
    graph_input: dict[str, object] = {
        "question": payload.question,
        "top_k": payload.top_k,
        "steps": [],
    }
    if payload.prompt_version is not None:
        graph_input["prompt_version"] = payload.prompt_version

    result = _rag_graph.invoke(graph_input)
    hits = result.get("hits", [])

    sources = [
        SourceItem(
            source=h.source,
            title=h.title,
            chunk_index=h.chunk_index,
            rrf_score=round(h.rrf_score, 6),
            vector_score=round(h.vector_score, 4) if h.vector_score is not None else None,
            lexical_score=round(h.lexical_score, 4) if h.lexical_score is not None else None,
            rerank_score=round(h.rerank_score, 4) if h.rerank_score is not None else None,
            excerpt=h.content[:220],
        )
        for h in hits
    ]

    return QueryResponse(
        answer=result.get("answer", ""),
        context_sufficient=bool(result.get("context_sufficient", False)),
        steps=result.get("steps", []),
        sources=sources,
        prompt_version=str(result.get("prompt_version") or settings.prompt_version),
        tool_used=result.get("tool_name"),
        requery_count=int(result.get("requery_count", 0)),
        trace_id=result.get("trace_id"),
        timings_ms=result.get("node_timings"),
    )


@app.post(
    "/documents",
    status_code=202,
    response_model=DocumentUploadResponse,
    operation_id="uploadDocument",
)
async def upload_document(
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str | None, Form()] = None,
) -> DocumentUploadResponse:
    source = _sanitize_upload_filename(file.filename)
    ext = Path(source).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Formato não suportado. Envie arquivos .md ou .txt.",
        )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Arquivo excede o limite máximo de 5 MiB.",
        )
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Arquivo vazio.")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="Arquivo deve estar codificado em UTF-8 válido.",
        ) from exc

    if not text.strip():
        raise HTTPException(status_code=400, detail="Arquivo vazio.")

    resolved_title = title.strip() if title and title.strip() else extract_title(text, Path(source).stem)
    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    s3_key = f"documents/{content_hash[:12]}_{source}"
    event_id = str(uuid.uuid4())
    uploaded_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    event = DocumentIngestEvent(
        event_id=event_id,
        bucket=settings.s3_bucket_name,
        key=s3_key,
        source=source,
        title=resolved_title,
        content_hash=content_hash,
        uploaded_at=uploaded_at,
    )

    try:
        s3 = aws_clients.get_s3_client()
        s3.put_object(
            Bucket=settings.s3_bucket_name,
            Key=s3_key,
            Body=raw_bytes,
            ContentType="text/markdown; charset=utf-8" if ext == ".md" else "text/plain; charset=utf-8",
        )

        sqs = aws_clients.get_sqs_client()
        queue_url = sqs.get_queue_url(QueueName=settings.sqs_queue_name)["QueueUrl"]
        sqs_response = sqs.send_message(
            QueueUrl=queue_url,
            MessageBody=event.model_dump_json(),
        )
    except (ClientError, BotoCoreError) as exc:
        logger.warning("Falha AWS/LocalStack ao processar upload (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Serviço de armazenamento ou mensageria indisponível.",
        ) from exc

    return DocumentUploadResponse(
        event_id=event_id,
        source=source,
        title=resolved_title,
        content_hash=content_hash,
        s3_bucket=settings.s3_bucket_name,
        s3_key=s3_key,
        sqs_message_id=str(sqs_response["MessageId"]),
    )
