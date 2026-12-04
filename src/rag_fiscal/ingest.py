import hashlib
from pathlib import Path
from typing import Any

from rag_fiscal.chunker import chunk_text
from rag_fiscal.config import settings
from rag_fiscal.db import get_connection, upsert_document_chunks
from rag_fiscal.ollama_client import embed_texts

DEFAULT_DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"


def extract_title(text: str, fallback: str) -> str:
    """Extrai o título H1 do Markdown ou usa o nome do arquivo."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback


def ingest_document_text(
    conn: Any,
    *,
    source: str,
    title: str,
    text: str,
    content_hash: str | None = None,
) -> tuple[int, bool, int]:
    """Faz chunking, verifica hash existente no Postgres e indexa embeddings de forma idempotente."""
    chunks = chunk_text(
        text,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise ValueError(f"Documento '{source}' vazio após chunking.")

    resolved_hash = content_hash or hashlib.sha256(text.encode("utf-8")).hexdigest()

    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, content_hash FROM documents WHERE source = %s",
            (source,),
        )
        existing = cur.fetchone()

    if existing and existing[1] == resolved_hash:
        return int(existing[0]), False, len(chunks)

    embeddings = embed_texts(chunks)
    document_id, changed = upsert_document_chunks(
        conn,
        source=source,
        title=title,
        content_hash=resolved_hash,
        chunks=chunks,
        embeddings=embeddings,
    )
    return document_id, changed, len(chunks)


def ingest_directory(docs_dir: Path = DEFAULT_DOCS_DIR) -> tuple[int, int]:
    """Lê todos os arquivos `.md` de `docs_dir`, gera embeddings no Ollama e salva no Postgres."""
    files = sorted(docs_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo .md encontrado em {docs_dir}")

    updated_docs = 0
    total_chunks = 0

    with get_connection() as conn:
        for file_path in files:
            raw = file_path.read_text(encoding="utf-8")
            content_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            title = extract_title(raw, file_path.stem)
            _, changed, num_chunks = ingest_document_text(
                conn,
                source=file_path.name,
                title=title,
                text=raw,
                content_hash=content_hash,
            )
            status = "INDEXADO" if changed else "SEM ALTERACAO"
            print(f"[{status}] {file_path.name} -> {num_chunks} chunks")
            if changed:
                updated_docs += 1
            total_chunks += num_chunks

    return updated_docs, total_chunks


if __name__ == "__main__":
    updated, chunks = ingest_directory()
    print(f"\nConcluído: {updated} documento(s) atualizado(s), {chunks} chunks totais.")
