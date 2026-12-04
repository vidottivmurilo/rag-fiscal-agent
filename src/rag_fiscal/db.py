from dataclasses import dataclass

import psycopg
from pgvector.psycopg import register_vector

from rag_fiscal.config import settings


@dataclass(slots=True)
class SearchResult:
    """Resultado de uma busca (vetorial, lexical ou híbrida) no PostgreSQL."""

    chunk_id: int
    source: str
    title: str
    chunk_index: int
    content: str
    score: float


def get_connection() -> psycopg.Connection:
    """Abre uma conexão PostgreSQL com suporte nativo ao tipo `vector` do pgvector."""
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


def upsert_document_chunks(
    conn: psycopg.Connection,
    *,
    source: str,
    title: str,
    content_hash: str,
    chunks: list[str],
    embeddings: list[list[float]],
) -> tuple[int, bool]:
    """Salva documento e chunks de forma idempotente; pula reescrita se o hash não mudou."""
    if len(chunks) != len(embeddings):
        raise ValueError("Quantidade de chunks e embeddings deve ser igual")

    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, content_hash FROM documents WHERE source = %s",
            (source,),
        )
        existing = cur.fetchone()

        if existing and existing[1] == content_hash:
            return int(existing[0]), False

        if existing:
            document_id = int(existing[0])
            cur.execute(
                """
                UPDATE documents
                SET title = %s, content_hash = %s, updated_at = NOW()
                WHERE id = %s
                """,
                (title, content_hash, document_id),
            )
            cur.execute("DELETE FROM document_chunks WHERE document_id = %s", (document_id,))
        else:
            cur.execute(
                """
                INSERT INTO documents (source, title, content_hash)
                VALUES (%s, %s, %s)
                RETURNING id
                """,
                (source, title, content_hash),
            )
            document_id = int(cur.fetchone()[0])

        rows = [
            (document_id, idx, chunk, embedding)
            for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
        ]
        cur.executemany(
            """
            INSERT INTO document_chunks (document_id, chunk_index, content, embedding)
            VALUES (%s, %s, %s, %s)
            """,
            rows,
        )

    conn.commit()
    return document_id, True


def vector_search(
    conn: psycopg.Connection,
    query_embedding: list[float],
    limit: int = 10,
) -> list[SearchResult]:
    """Busca chunks mais próximos por similaridade de cosseno (`1 - (embedding <=> query)`)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                c.id,
                d.source,
                d.title,
                c.chunk_index,
                c.content,
                1 - (c.embedding <=> %s::vector) AS similarity
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            (query_embedding, query_embedding, limit),
        )
        rows = cur.fetchall()

    return [
        SearchResult(
            chunk_id=int(r[0]),
            source=str(r[1]),
            title=str(r[2]),
            chunk_index=int(r[3]),
            content=str(r[4]),
            score=float(r[5]),
        )
        for r in rows
    ]


def lexical_search(
    conn: psycopg.Connection,
    query_text: str,
    limit: int = 10,
) -> list[SearchResult]:
    """Busca lexical usando índice GIN (`tsvector` em português) e `ts_rank_cd`."""
    cleaned = query_text.strip()
    if not cleaned:
        return []

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                c.id,
                d.source,
                d.title,
                c.chunk_index,
                c.content,
                ts_rank_cd(c.tsv, websearch_to_tsquery('portuguese', %s)) AS rank_score
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.tsv @@ websearch_to_tsquery('portuguese', %s)
            ORDER BY rank_score DESC
            LIMIT %s
            """,
            (cleaned, cleaned, limit),
        )
        rows = cur.fetchall()

    return [
        SearchResult(
            chunk_id=int(r[0]),
            source=str(r[1]),
            title=str(r[2]),
            chunk_index=int(r[3]),
            content=str(r[4]),
            score=float(r[5]),
        )
        for r in rows
    ]
