from __future__ import annotations

import contextvars
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from rag_fiscal.config import settings
from rag_fiscal.observability import BaseTraceManager, NullTraceManager, create_trace_manager
from rag_fiscal.ollama_client import chat_completion_with_metadata
from rag_fiscal.prompts import load_prompt_pair
from rag_fiscal.retrieval import HybridSearchHit, hybrid_search_with_timings
from rag_fiscal.tools import detect_and_run_tool, should_call_tool

_NULL_TRACE = NullTraceManager()
_CURRENT_TRACE: contextvars.ContextVar[BaseTraceManager | None] = contextvars.ContextVar(
    "rag_current_trace",
    default=None,
)


def _get_trace() -> BaseTraceManager:
    return _CURRENT_TRACE.get() or _NULL_TRACE

INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"ignore\s+(todas\s+as\s+)?instru[çc][õo]es", re.IGNORECASE),
    re.compile(r"(reveal|show|print)\s+(your\s+)?system\s+prompt", re.IGNORECASE),
)

_FISCAL_EXPANSIONS: tuple[tuple[str, str], ...] = (
    ("cfop", "CFOP venda mercadoria substituicao tributaria NF-e"),
    ("csosn", "Simples Nacional CSOSN PGDAS-D ICMS-ST"),
    ("iss", "ISS LC 116 retencao fonte aliquota municipio"),
    ("irrf", "IRRF DARF 1708 CSRF 5952 retencao servicos PJ"),
    ("csrf", "CSRF 4,65% DARF 5952 PIS COFINS CSLL"),
    ("zulaine", "Guindaste Zulaine POP-ZUL-01 pino coquilho saca-pinos K-94"),
    ("pato", "Grupo Pato Dourado Norma N-9942 CFOP-BETA-991 TDE-08"),
)


class RagState(TypedDict, total=False):
    question: str
    retrieval_query: str
    top_k: int
    blocked: bool
    block_reason: str
    hits: list[HybridSearchHit]
    context_sufficient: bool
    requery_count: int
    prompt_version: str
    tool_name: str | None
    tool_output: str | None
    node_timings: dict[str, float]
    trace_id: str | None
    answer: str
    steps: list[str]


class _TracedGraph:
    """Wrapper fail-safe que abre e finaliza o trace Langfuse por invocação do StateGraph."""

    def __init__(
        self,
        compiled: Any,
        *,
        default_prompt_version: str,
        trace_factory: Callable[..., BaseTraceManager],
    ) -> None:
        self._compiled = compiled
        self._default_prompt_version = default_prompt_version
        self._trace_factory = trace_factory

    def invoke(self, input_state: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        question = str(input_state.get("question", ""))
        top_k = int(input_state.get("top_k", 4))
        prompt_ver = str(input_state.get("prompt_version") or self._default_prompt_version)

        trace = self._trace_factory(
            question=question,
            top_k=top_k,
            prompt_version=prompt_ver,
        )
        token = _CURRENT_TRACE.set(trace)
        out: dict[str, Any] | None = None
        try:
            out = self._compiled.invoke(input_state, *args, **kwargs)
            out["trace_id"] = trace.trace_id
            return out
        finally:
            try:
                if out is not None:
                    trace.finish(
                        output={"answer": out.get("answer", "")},
                        metadata={
                            "steps": out.get("steps", []),
                            "node_timings": out.get("node_timings", {}),
                            "tool_used": out.get("tool_name"),
                            "requery_count": out.get("requery_count", 0),
                        },
                    )
                else:
                    trace.finish()
            finally:
                _CURRENT_TRACE.reset(token)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._compiled, item)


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


def _expand_fiscal_query(current_query: str, original_question: str) -> str:
    lowered = original_question.lower()
    extras = [expansion for key, expansion in _FISCAL_EXPANSIONS if key in lowered]
    suffix = " ".join(extras) if extras else "norma fiscal tributária procedimento interno"
    expanded = f"{original_question.strip()} {suffix}".strip()
    if expanded == current_query.strip():
        return f"{original_question.strip()} detalhes regras aplicáveis".strip()
    return expanded


def build_rag_graph(
    *,
    retriever: Callable[[str, int], list[HybridSearchHit]] | None = None,
    llm_fn: Callable[[list[dict[str, str]]], str] | None = None,
    prompt_version: str | None = None,
    enable_requery: bool | None = None,
    max_requeries: int | None = None,
    requery_fn: Callable[[str], str] | None = None,
    prompts_dir: Path | None = None,
    trace_factory: Callable[..., BaseTraceManager] | None = None,
) -> _TracedGraph:
    """Monta e compila o StateGraph do agente RAG com tools/MCP, prompts versionados e tracing."""
    default_prompt_version = prompt_version or settings.prompt_version
    resolved_enable_requery = (retriever is None) if enable_requery is None else enable_requery
    resolved_max_requeries = settings.max_requeries if max_requeries is None else max_requeries
    active_trace_factory = trace_factory or create_trace_manager

    def guardrail_node(state: RagState) -> RagState:
        t0 = time.perf_counter()
        question = state.get("question", "")
        blocked, reason = _check_guardrail(question)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        steps = [*state.get("steps", []), "guardrail"]
        timings = dict(state.get("node_timings") or {})
        timings["guardrail_ms"] = elapsed_ms

        _get_trace().record_span(
            "guardrail",
            input_data={"question": question},
            output_data={"blocked": blocked, "reason": reason},
            duration_ms=elapsed_ms,
        )
        return {
            "blocked": blocked,
            "block_reason": reason,
            "steps": steps,
            "node_timings": timings,
            "requery_count": int(state.get("requery_count", 0)),
            "prompt_version": state.get("prompt_version") or default_prompt_version,
            "tool_name": state.get("tool_name"),
            "tool_output": state.get("tool_output"),
        }

    def route_after_guardrail(state: RagState) -> str:
        return "refuse" if state.get("blocked") else "retrieve"

    def retrieve_node(state: RagState) -> RagState:
        top_k = state.get("top_k", 4)
        query = state.get("retrieval_query") or state["question"]
        timings = dict(state.get("node_timings") or {})

        if retriever is None:
            result = hybrid_search_with_timings(query, limit=top_k)
            hits = result.hits
            step_retrieval_ms = round(result.retrieval_ms, 2)
            step_rerank_ms = round(result.rerank_ms, 2)
        else:
            t0 = time.perf_counter()
            hits = retriever(query, top_k)
            step_retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            step_rerank_ms = 0.0

        timings["retrieval_ms"] = round(timings.get("retrieval_ms", 0.0) + step_retrieval_ms, 2)
        if retriever is None:
            timings["rerank_ms"] = round(timings.get("rerank_ms", 0.0) + step_rerank_ms, 2)

        trace = _get_trace()
        trace.record_span(
            "retrieve",
            input_data={"query": query, "top_k": top_k},
            output_data={"hits_count": len(hits), "sources": [h.source for h in hits]},
            metadata={"retrieval_ms": step_retrieval_ms, "rerank_ms": step_rerank_ms},
            duration_ms=step_retrieval_ms + step_rerank_ms,
        )
        trace.record_span(
            "hybrid-retrieval",
            input_data={"query": query, "top_k": top_k},
            output_data={"hits_count": len(hits)},
            duration_ms=step_retrieval_ms,
        )
        if step_rerank_ms > 0:
            trace.record_span(
                "cross-encoder-rerank",
                input_data={"query": query, "top_k": top_k},
                output_data={"hits_count": len(hits)},
                duration_ms=step_rerank_ms,
            )

        steps = [*state.get("steps", []), "retrieve"]
        return {"hits": hits, "steps": steps, "node_timings": timings}

    def grade_context_node(state: RagState) -> RagState:
        t0 = time.perf_counter()
        sufficient = _has_sufficient_context(state.get("hits", []))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        steps = [*state.get("steps", []), "grade_context"]

        _get_trace().record_span(
            "grade_context",
            input_data={"hits_count": len(state.get("hits", []))},
            output_data={"context_sufficient": sufficient},
            duration_ms=elapsed_ms,
        )
        return {"context_sufficient": sufficient, "steps": steps}

    def route_after_grade(state: RagState) -> str:
        sufficient = bool(state.get("context_sufficient"))
        requery_count = int(state.get("requery_count", 0))
        if not sufficient and resolved_enable_requery and requery_count < resolved_max_requeries:
            return "requery"
        if should_call_tool(state["question"]) and state.get("tool_name") is None:
            return "tool_call"
        if sufficient:
            return "generate"
        return "refuse"

    def requery_node(state: RagState) -> RagState:
        t0 = time.perf_counter()
        current_query = state.get("retrieval_query") or state["question"]
        if requery_fn is not None:
            candidate = requery_fn(current_query).strip()
            new_query = candidate or _expand_fiscal_query(current_query, state["question"])
        else:
            new_query = _expand_fiscal_query(current_query, state["question"])

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        next_count = int(state.get("requery_count", 0)) + 1
        steps = [*state.get("steps", []), "requery"]
        timings = dict(state.get("node_timings") or {})
        timings["requery_ms"] = round(timings.get("requery_ms", 0.0) + elapsed_ms, 2)

        _get_trace().record_span(
            "requery",
            input_data={"query": current_query},
            output_data={"retrieval_query": new_query, "requery_count": next_count},
            duration_ms=elapsed_ms,
        )
        return {
            "retrieval_query": new_query,
            "requery_count": next_count,
            "steps": steps,
            "node_timings": timings,
        }

    def tool_call_node(state: RagState) -> RagState:
        t0 = time.perf_counter()
        execution = detect_and_run_tool(state["question"])
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        steps = [*state.get("steps", []), "tool_call"]
        timings = dict(state.get("node_timings") or {})
        timings["tool_ms"] = elapsed_ms

        _get_trace().record_span(
            "tool_call",
            input_data={"question": state["question"]},
            output_data={"tool_name": execution.tool_name if execution else None},
            duration_ms=elapsed_ms,
        )
        if execution is None:
            return {"steps": steps, "node_timings": timings}
        return {
            "tool_name": execution.tool_name,
            "tool_output": execution.formatted_output,
            "steps": steps,
            "node_timings": timings,
        }

    def generate_node(state: RagState) -> RagState:
        t0 = time.perf_counter()
        target_version = state.get("prompt_version") or default_prompt_version
        pair = load_prompt_pair(target_version, prompts_dir=prompts_dir)
        context_str = _format_context(state.get("hits", [])) or "Nenhum trecho documental recuperado."
        tool_name = state.get("tool_name")
        tool_output = state.get("tool_output")
        tool_section = (
            f"Ferramenta acionada: {tool_name}\n{tool_output}"
            if tool_output
            else "Nenhuma ferramenta acionada."
        )
        user_content = pair.user_template.format(
            context=context_str,
            tool_section=tool_section,
            question=state["question"],
        )
        messages = [
            {"role": "system", "content": pair.system_prompt},
            {"role": "user", "content": user_content},
        ]

        if llm_fn is not None:
            answer = llm_fn(messages)
            model_name = "custom-llm"
            prompt_tokens = 0
            completion_tokens = 0
        else:
            completion = chat_completion_with_metadata(messages)
            answer = completion.content
            model_name = completion.model
            prompt_tokens = completion.prompt_tokens
            completion_tokens = completion.completion_tokens

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        steps = [*state.get("steps", []), "generate"]
        timings = dict(state.get("node_timings") or {})
        timings["generate_ms"] = elapsed_ms

        _get_trace().record_generation(
            "generate",
            model=model_name,
            input_data=messages,
            output_data=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            metadata={"prompt_version": pair.version},
            duration_ms=elapsed_ms,
        )
        return {
            "answer": answer,
            "prompt_version": pair.version,
            "steps": steps,
            "node_timings": timings,
        }

    def refuse_node(state: RagState) -> RagState:
        t0 = time.perf_counter()
        reason = state.get("block_reason") or (
            "Não encontrei evidência suficiente nos documentos indexados para responder com segurança."
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        steps = [*state.get("steps", []), "refuse"]

        _get_trace().record_span(
            "refuse",
            input_data={"blocked": bool(state.get("blocked"))},
            output_data={"answer": reason},
            duration_ms=elapsed_ms,
        )
        return {
            "answer": reason,
            "prompt_version": state.get("prompt_version") or default_prompt_version,
            "steps": steps,
        }

    graph = StateGraph(RagState)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_context", grade_context_node)
    graph.add_node("requery", requery_node)
    graph.add_node("tool_call", tool_call_node)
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
        {
            "requery": "requery",
            "tool_call": "tool_call",
            "generate": "generate",
            "refuse": "refuse",
        },
    )
    graph.add_edge("requery", "retrieve")
    graph.add_edge("tool_call", "generate")
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)

    compiled = graph.compile()
    return _TracedGraph(
        compiled,
        default_prompt_version=default_prompt_version,
        trace_factory=active_trace_factory,
    )
