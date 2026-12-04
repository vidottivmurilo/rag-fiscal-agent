from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from rag_fiscal.config import settings

logger = logging.getLogger(__name__)
_WARNED_ONCE = False


def _log_langfuse_warning(exc: Exception) -> None:
    global _WARNED_ONCE
    if not _WARNED_ONCE:
        _WARNED_ONCE = True
        logger.warning("Langfuse indisponível ou com erro (%s); operando em modo fail-safe.", exc)


class BaseTraceManager:
    """Interface de tracing fail-safe para execução do grafo RAG."""

    trace_id: str | None = None

    def record_span(
        self,
        name: str,
        *,
        input_data: Any = None,
        output_data: Any = None,
        metadata: dict[str, Any] | None = None,
        duration_ms: float | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> None:
        return None

    def record_generation(
        self,
        name: str,
        *,
        model: str,
        input_data: Any = None,
        output_data: Any = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        metadata: dict[str, Any] | None = None,
        duration_ms: float | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> None:
        return None

    def finish(self, *, output: Any = None, metadata: dict[str, Any] | None = None) -> None:
        return None


class NullTraceManager(BaseTraceManager):
    """Implementação no-op quando `LANGFUSE_ENABLED=false` ou em fallback seguro."""

    trace_id: str | None = None


class RagTraceManager(BaseTraceManager):
    """Gerenciador fail-safe de traces Langfuse por execução do LangGraph."""

    def __init__(
        self,
        *,
        client: Any,
        question: str,
        top_k: int,
        prompt_version: str,
    ) -> None:
        self._client = client
        self._trace: Any = None
        self.trace_id: str | None = None
        generated_id = str(uuid.uuid4())
        try:
            self._trace = self._client.trace(
                id=generated_id,
                name="rag-query",
                input={"question": question},
                metadata={"top_k": top_k, "prompt_version": prompt_version},
                tags=[prompt_version],
            )
            self.trace_id = str(getattr(self._trace, "id", None) or generated_id)
        except Exception as exc:  # noqa: BLE001
            _log_langfuse_warning(exc)
            self._trace = None
            self.trace_id = None

    def _resolve_times(
        self,
        duration_ms: float | None,
        start_time: datetime | None,
        end_time: datetime | None,
    ) -> tuple[datetime, datetime]:
        resolved_end = end_time or datetime.now(UTC)
        if start_time is not None:
            return start_time, resolved_end
        delta = timedelta(milliseconds=max(0.0, duration_ms or 0.0))
        return resolved_end - delta, resolved_end

    def record_span(
        self,
        name: str,
        *,
        input_data: Any = None,
        output_data: Any = None,
        metadata: dict[str, Any] | None = None,
        duration_ms: float | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> None:
        if self._trace is None:
            return
        try:
            resolved_start, resolved_end = self._resolve_times(duration_ms, start_time, end_time)
            self._trace.span(
                name=name,
                input=input_data,
                output=output_data,
                metadata=metadata or {},
                start_time=resolved_start,
                end_time=resolved_end,
            )
        except Exception as exc:  # noqa: BLE001
            _log_langfuse_warning(exc)

    def record_generation(
        self,
        name: str,
        *,
        model: str,
        input_data: Any = None,
        output_data: Any = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        metadata: dict[str, Any] | None = None,
        duration_ms: float | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> None:
        if self._trace is None:
            return
        try:
            resolved_start, resolved_end = self._resolve_times(duration_ms, start_time, end_time)
            self._trace.generation(
                name=name,
                model=model,
                input=input_data,
                output=output_data,
                usage={
                    "input": int(prompt_tokens),
                    "output": int(completion_tokens),
                    "total": int(prompt_tokens) + int(completion_tokens),
                },
                metadata=metadata or {},
                start_time=resolved_start,
                end_time=resolved_end,
            )
        except Exception as exc:  # noqa: BLE001
            _log_langfuse_warning(exc)

    def finish(self, *, output: Any = None, metadata: dict[str, Any] | None = None) -> None:
        if self._trace is None:
            return
        try:
            self._trace.update(output=output, metadata=metadata or {})
        except Exception as exc:  # noqa: BLE001
            _log_langfuse_warning(exc)
        try:
            self._client.flush()
        except Exception as exc:  # noqa: BLE001
            _log_langfuse_warning(exc)


def create_trace_manager(
    *,
    question: str,
    top_k: int,
    prompt_version: str,
    client: Any | None = None,
) -> BaseTraceManager:
    """Cria `RagTraceManager` quando Langfuse está habilitado e configurado, ou `NullTraceManager`."""
    if client is not None:
        return RagTraceManager(
            client=client,
            question=question,
            top_k=top_k,
            prompt_version=prompt_version,
        )

    if (
        not settings.langfuse_enabled
        or not settings.langfuse_public_key.strip()
        or not settings.langfuse_secret_key.strip()
    ):
        return NullTraceManager()

    try:
        from langfuse import Langfuse

        langfuse_client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        return RagTraceManager(
            client=langfuse_client,
            question=question,
            top_k=top_k,
            prompt_version=prompt_version,
        )
    except Exception as exc:  # noqa: BLE001
        _log_langfuse_warning(exc)
        return NullTraceManager()
