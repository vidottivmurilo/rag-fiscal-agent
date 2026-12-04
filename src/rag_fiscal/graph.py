import re
from collections.abc import Callable
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from rag_fiscal.ollama_client import chat_completion
from rag_fiscal.retrieval import HybridSearchHit, hybrid_search

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"ignore\s+(todas\s+as\s+)?instru[çc][õo]es", re.IGNORECASE),
    re.compile(r"(reveal|show|print)\s+(your\s+)?system\s+prompt", re.IGNORECASE),
)

SYSTEM_PROMPT = (
    "Você é um assistente especialista em normas fiscais, tributárias e procedimentos internos. "
    "Responda em português de forma objetiva usando EXCLUSIVAMENTE os trechos fornecidos no contexto. "
    "Sempre cite as fontes no formato [arquivo#chunk]. "
    "Se a informação não estiver no contexto, diga claramente que não encontrou base nos documentos."
)


class RagState(TypedDict, total=False):
    question: str
    top_k: int
    blocked: bool
    block_reason: str
    hits: list[HybridSearchHit]
    context_sufficient: bool
    answer: str
    steps: list[str]


def _check_guardrail(question: str) -> tuple[bool, str]:
    cleaned = question.strip()
    if len(cleaned) < 3:
        return True, "Pergunta muito curta para consulta."
    for pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return True, "Solicitação bloqueada pelo guardrail de segurança."
    return False, ""


def _has_sufficient_context(hits: list[HybridSearchHit]) -> bool:
    if not hits:
        return False
    best = hits[0]
    if best.lexical_score is not None and best.lexical_score > 0:
        return True
    return best.vector_score is not None and best.vector_score >= 0.30


def _format_context(hits: list[HybridSearchHit]) -> str:
    blocks = []
    for hit in hits:
        blocks.append(f"[{hit.source}#{hit.chunk_index}] ({hit.title})\n{hit.content}")
    return "\n\n---\n\n".join(blocks)


def build_rag_graph(
    *,
    retriever: Callable[[str, int], list[HybridSearchHit]] | None = None,
    llm_fn: Callable[[list[dict[str, str]]], str] | None = None,
):
    """Monta e compila o StateGraph do agente RAG com guardrail e verificação de contexto."""
    retrieve_fn = retriever or (lambda q, k: hybrid_search(q, limit=k))
    generate_fn = llm_fn or chat_completion

    def guardrail_node(state: RagState) -> RagState:
        blocked, reason = _check_guardrail(state.get("question", ""))
        steps = [*state.get("steps", []), "guardrail"]
        return {"blocked": blocked, "block_reason": reason, "steps": steps}

    def route_after_guardrail(state: RagState) -> str:
        return "refuse" if state.get("blocked") else "retrieve"

    def retrieve_node(state: RagState) -> RagState:
        top_k = state.get("top_k", 4)
        hits = retrieve_fn(state["question"], top_k)
        steps = [*state.get("steps", []), "retrieve"]
        return {"hits": hits, "steps": steps}

    def grade_context_node(state: RagState) -> RagState:
        sufficient = _has_sufficient_context(state.get("hits", []))
        steps = [*state.get("steps", []), "grade_context"]
        return {"context_sufficient": sufficient, "steps": steps}

    def route_after_grade(state: RagState) -> str:
        return "generate" if state.get("context_sufficient") else "refuse"

    def generate_node(state: RagState) -> RagState:
        context_str = _format_context(state.get("hits", []))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Contexto:\n{context_str}\n\nPergunta: {state['question']}",
            },
        ]
        answer = generate_fn(messages)
        steps = [*state.get("steps", []), "generate"]
        return {"answer": answer, "steps": steps}

    def refuse_node(state: RagState) -> RagState:
        reason = state.get("block_reason") or (
            "Não encontrei evidência suficiente nos documentos indexados para responder com segurança."
        )
        steps = [*state.get("steps", []), "refuse"]
        return {"answer": reason, "steps": steps}

    graph = StateGraph(RagState)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_context", grade_context_node)
    graph.add_node("generate", generate_node)
    graph.add_node("refuse", refuse_node)

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges(
        "guardrail",
        route_after_guardrail,
        {"retrieve": "retrieve", "refuse": "refuse"},
    )
    graph.add_edge("retrieve", "grade_context")
    graph.add_conditional_edges(
        "grade_context",
        route_after_grade,
        {"generate": "generate", "refuse": "refuse"},
    )
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)

    return graph.compile()
