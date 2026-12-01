import sys

from rag_fiscal.db import get_connection, vector_search
from rag_fiscal.ollama_client import embed_texts


def main() -> None:
    if len(sys.argv) < 2:
        print('Uso: uv run python -m rag_fiscal.search "sua pergunta fiscal"')
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    query_vec = embed_texts([query])[0]

    with get_connection() as conn:
        results = vector_search(conn, query_vec, limit=4)

    print(f"\nConsulta: {query}\n" + "-" * 60)
    for i, item in enumerate(results, start=1):
        preview = item.content.replace("\n", " ")[:220]
        print(f"{i}. [{item.similarity:.4f}] {item.source} (chunk #{item.chunk_index})")
        print(f"   {preview}...\n")


if __name__ == "__main__":
    main()
