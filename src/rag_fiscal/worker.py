from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import psycopg
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import BaseModel, Field, ValidationError

from rag_fiscal.aws_clients import get_s3_client, get_sqs_client
from rag_fiscal.config import settings
from rag_fiscal.db import get_connection
from rag_fiscal.ingest import extract_title, ingest_document_text

logger = logging.getLogger(__name__)


class PermanentMessageError(ValueError):
    """Erro irrecuperável de payload/documento que deve ir diretamente para a DLQ."""


class WorkerIngestPayload(BaseModel):
    """Schema mínimo aceito pelo worker para processar eventos de ingestão."""

    bucket: str = Field(..., min_length=1)
    key: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)
    title: str | None = None
    content_hash: str | None = None
    event_id: str | None = None


def _extract_receive_count(message: dict[str, Any]) -> int:
    attrs = message.get("Attributes") or message.get("MessageSystemAttributes") or {}
    raw_value = attrs.get("ApproximateReceiveCount", "1")
    try:
        return max(1, int(raw_value))
    except (TypeError, ValueError):
        return 1


def _parse_ingest_payload(body_raw: str) -> WorkerIngestPayload:
    try:
        parsed = json.loads(body_raw)
    except json.JSONDecodeError as exc:
        raise PermanentMessageError(f"JSON inválido na mensagem SQS: {exc}") from exc

    if not isinstance(parsed, dict):
        raise PermanentMessageError("Corpo da mensagem SQS deve ser um objeto JSON.")

    try:
        return WorkerIngestPayload.model_validate(parsed)
    except ValidationError as exc:
        raise PermanentMessageError(f"Payload SQS inválido: {exc}") from exc


def _send_to_dlq(
    sqs_client: Any,
    *,
    dlq_url: str,
    queue_url: str,
    receipt_handle: str | None,
    body_raw: str,
    error_msg: str,
    receive_count: int,
) -> None:
    envelope = {
        "original_body": body_raw,
        "error": error_msg,
        "receive_count": receive_count,
        "failed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    sqs_client.send_message(
        QueueUrl=dlq_url,
        MessageBody=json.dumps(envelope, ensure_ascii=False),
    )
    if receipt_handle:
        sqs_client.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt_handle)


def _process_sqs_message_sync(
    message: dict[str, Any],
    *,
    s3_client: Any,
    sqs_client: Any,
    queue_url: str,
    dlq_url: str,
    conn_factory: Callable[[], Any],
    max_receive_count: int,
    visibility_timeout: int,
) -> str:
    receipt_handle = message.get("ReceiptHandle")
    body_raw = str(message.get("Body") or "")
    receive_count = _extract_receive_count(message)

    try:
        payload = _parse_ingest_payload(body_raw)
    except PermanentMessageError as exc:
        logger.error("Poison pill na fila SQS (receive_count=%d): %s", receive_count, exc)
        _send_to_dlq(
            sqs_client,
            dlq_url=dlq_url,
            queue_url=queue_url,
            receipt_handle=receipt_handle,
            body_raw=body_raw,
            error_msg=str(exc),
            receive_count=receive_count,
        )
        return "dlq"

    try:
        obj = s3_client.get_object(Bucket=payload.bucket, Key=payload.key)
        raw_bytes = obj["Body"].read()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PermanentMessageError(f"Arquivo '{payload.key}' não é UTF-8 válido.") from exc

        resolved_title = (
            payload.title.strip()
            if payload.title and payload.title.strip()
            else extract_title(text, Path(payload.source).stem)
        )

        with conn_factory() as conn:
            try:
                doc_id, changed, num_chunks = ingest_document_text(
                    conn,
                    source=payload.source,
                    title=resolved_title,
                    text=text,
                    content_hash=payload.content_hash,
                )
            except ValueError as exc:
                raise PermanentMessageError(str(exc)) from exc

        if receipt_handle:
            sqs_client.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt_handle)

        status = "processed" if changed else "idempotent"
        logger.info(
            "Mensagem processada (%s): source=%s doc_id=%s chunks=%d",
            status,
            payload.source,
            doc_id,
            num_chunks,
        )
        return status

    except PermanentMessageError as exc:
        logger.error(
            "Erro permanente ao processar '%s' (receive_count=%d): %s",
            payload.source,
            receive_count,
            exc,
        )
        _send_to_dlq(
            sqs_client,
            dlq_url=dlq_url,
            queue_url=queue_url,
            receipt_handle=receipt_handle,
            body_raw=body_raw,
            error_msg=str(exc),
            receive_count=receive_count,
        )
        return "dlq"

    except (
        ClientError,
        BotoCoreError,
        httpx.HTTPError,
        psycopg.Error,
        OSError,
        TimeoutError,
        RuntimeError,
    ) as exc:
        logger.warning(
            "Falha ao processar '%s' (receive_count=%d/%d): %s",
            payload.source,
            receive_count,
            max_receive_count,
            exc,
        )
        if receive_count >= max_receive_count:
            _send_to_dlq(
                sqs_client,
                dlq_url=dlq_url,
                queue_url=queue_url,
                receipt_handle=receipt_handle,
                body_raw=body_raw,
                error_msg=str(exc),
                receive_count=receive_count,
            )
            return "dlq"

        if receipt_handle:
            backoff = min(max(1, visibility_timeout), max(2, receive_count * 2))
            try:
                sqs_client.change_message_visibility(
                    QueueUrl=queue_url,
                    ReceiptHandle=receipt_handle,
                    VisibilityTimeout=backoff,
                )
            except (ClientError, BotoCoreError) as vis_exc:
                logger.warning("Falha ao ajustar VisibilityTimeout: %s", vis_exc)
        return "retry"


async def process_sqs_message(
    message: dict[str, Any],
    *,
    s3_client: Any,
    sqs_client: Any,
    queue_url: str,
    dlq_url: str,
    conn_factory: Callable[[], Any] = get_connection,
    max_receive_count: int | None = None,
    visibility_timeout: int | None = None,
) -> str:
    """Processa uma mensagem SQS de ingestão em thread dedicada mantendo commit antes do ack."""
    effective_max = (
        max_receive_count
        if max_receive_count is not None
        else settings.worker_max_receive_count
    )
    effective_vis = (
        visibility_timeout
        if visibility_timeout is not None
        else settings.worker_visibility_timeout
    )
    return await asyncio.to_thread(
        _process_sqs_message_sync,
        message,
        s3_client=s3_client,
        sqs_client=sqs_client,
        queue_url=queue_url,
        dlq_url=dlq_url,
        conn_factory=conn_factory,
        max_receive_count=effective_max,
        visibility_timeout=effective_vis,
    )


async def poll_once(
    *,
    s3_client: Any | None = None,
    sqs_client: Any | None = None,
    queue_url: str | None = None,
    dlq_url: str | None = None,
    conn_factory: Callable[[], Any] = get_connection,
    max_messages: int = 1,
    wait_time_seconds: int | None = None,
    visibility_timeout: int | None = None,
    max_receive_count: int | None = None,
) -> list[str]:
    """Busca até `max_messages` na fila SQS e processa cada mensagem sequencialmente."""
    s3 = s3_client or get_s3_client()
    sqs = sqs_client or get_sqs_client()

    resolved_queue_url = queue_url or await asyncio.to_thread(
        lambda: sqs.get_queue_url(QueueName=settings.sqs_queue_name)["QueueUrl"]
    )
    resolved_dlq_url = dlq_url or await asyncio.to_thread(
        lambda: sqs.get_queue_url(QueueName=settings.sqs_dlq_name)["QueueUrl"]
    )

    effective_wait = (
        wait_time_seconds if wait_time_seconds is not None else settings.worker_poll_wait_seconds
    )
    effective_vis = (
        visibility_timeout
        if visibility_timeout is not None
        else settings.worker_visibility_timeout
    )

    response = await asyncio.to_thread(
        sqs.receive_message,
        QueueUrl=resolved_queue_url,
        MaxNumberOfMessages=max(1, min(10, max_messages)),
        WaitTimeSeconds=effective_wait,
        VisibilityTimeout=effective_vis,
        MessageSystemAttributeNames=["ApproximateReceiveCount"],
    )
    messages = response.get("Messages", [])
    outcomes: list[str] = []
    for msg in messages:
        outcome = await process_sqs_message(
            msg,
            s3_client=s3,
            sqs_client=sqs,
            queue_url=resolved_queue_url,
            dlq_url=resolved_dlq_url,
            conn_factory=conn_factory,
            max_receive_count=max_receive_count,
            visibility_timeout=effective_vis,
        )
        outcomes.append(outcome)
    return outcomes


async def run_worker(
    *,
    once: bool = False,
    max_messages: int = 1,
    stop_event: asyncio.Event | None = None,
    s3_client: Any | None = None,
    sqs_client: Any | None = None,
    conn_factory: Callable[[], Any] = get_connection,
) -> None:
    """Executa o loop assíncrono do worker SQS com shutdown gracioso em SIGINT/SIGTERM."""
    shutdown_event = stop_event or asyncio.Event()
    s3 = s3_client or get_s3_client()
    sqs = sqs_client or get_sqs_client()

    def _request_shutdown(*_args: Any) -> None:
        logger.info("Sinal de encerramento recebido; finalizando após o lote atual...")
        shutdown_event.set()

    previous_handlers: dict[int, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _request_shutdown)
        except (ValueError, OSError):
            pass

    try:
        while not shutdown_event.is_set():
            await poll_once(
                s3_client=s3,
                sqs_client=sqs,
                conn_factory=conn_factory,
                max_messages=max_messages,
                wait_time_seconds=0 if once else settings.worker_poll_wait_seconds,
            )
            if once:
                break
    finally:
        for sig, handler in previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Worker assíncrono SQS/S3 -> pgvector")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Processa um único lote da fila SQS e encerra.",
    )
    parser.add_argument(
        "--max-messages",
        type=int,
        default=1,
        help="Número máximo de mensagens por polling SQS (1..10, default=1).",
    )
    args = parser.parse_args()
    try:
        asyncio.run(run_worker(once=args.once, max_messages=args.max_messages))
    except KeyboardInterrupt:
        logger.info("Worker interrompido via teclado.")


if __name__ == "__main__":
    main()
