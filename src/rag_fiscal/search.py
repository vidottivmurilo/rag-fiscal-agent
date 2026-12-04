import sys

from rag_fiscal.retrieval import hybrid_search


def main() -> None:
    if len(sys.argv) < 2:
        print('Uso: uv run python -m rag_fiscal.search "sua pergunta fiscal"')
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    results = hybrid_search(query, limit=4)

    print(f"\nConsulta híbrida (Vetorial + Lexical + RRF): {query}\n" + "-" * 60)
    for i, item in enumerate(results, start=1):
        vec = f"{item.vector_score:.4f}" if item.vector_score is not None else "-"
        lex = f"{item.lexical_score:.4f}" if item.lexical_score is not None else "-"
        preview = item.content.replace("\n", " ")[:200]
        print(
            f"{i}. [RRF={item.rrf_score:.4f} | vec={vec} | lex={lex}] "
            f"{item.source} (chunk #{item.chunk_index})"
        )
        print(f"   {preview}...\n")


if __name__ == "__main__":
    main()
