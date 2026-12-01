def chunk_text(text: str, chunk_size: int = 600, chunk_overlap: int = 100) -> list[str]:
    """Divide um texto em pedaços (chunks) com sobreposição, evitando cortar palavras no meio."""
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser maior que zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap deve estar entre 0 e chunk_size - 1")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(start + chunk_size, total_len)

        # Tenta quebrar em quebra de parágrafo, frase ou espaço antes de cortar uma palavra
        if end < total_len:
            for sep in ("\n\n", "\n", ". ", " "):
                pos = cleaned.rfind(sep, start + chunk_size // 2, end)
                if pos != -1:
                    end = pos + len(sep)
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break

        next_start = end - chunk_overlap
        start = next_start if next_start > start else end

    return chunks
