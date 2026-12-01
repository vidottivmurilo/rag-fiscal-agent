import hashlib
from pathlib import Path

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
            chunks = chunk_text(
                raw,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            embeddings = embed_texts(chunks)

            _, changed = upsert_document_chunks(
                conn,
                source=file_path.name,
                title=title,
                content_hash=content_hash,
                chunks=chunks,
                embeddings=embeddings,
            )
            status = "INDEXADO" if changed else "SEM ALTERACAO"
            print(f"[{status}] {file_path.name} -> {len(chunks)} chunks")
            if changed:
                updated_docs += 1
            total_chunks += len(chunks)

    return updated_docs, total_chunks


if __name__ == "__main__":
    updated, chunks = ingest_directory()
    print(f"\nConcluído: {updated} documento(s) atualizado(s), {chunks} chunks totais.")
