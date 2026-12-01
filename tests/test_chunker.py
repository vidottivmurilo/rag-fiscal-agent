import pytest

from rag_fiscal.chunker import chunk_text


def test_chunk_text_empty_returns_empty_list() -> None:
    assert chunk_text("   \n\t ") == []


def test_chunk_text_short_text_returns_single_chunk() -> None:
    text = "CFOP 5102 aplica-se à venda interna sem substituição tributária."
    assert chunk_text(text, chunk_size=200, chunk_overlap=20) == [text]


def test_chunk_text_splits_with_overlap() -> None:
    text = " ".join([f"palavra{i}" for i in range(60)])
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=25)

    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
    # Garante que há sobreposição entre chunks consecutivos
    assert chunks[0][-10:] in chunks[1]


def test_chunk_text_validates_arguments() -> None:
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, chunk_overlap=100)
