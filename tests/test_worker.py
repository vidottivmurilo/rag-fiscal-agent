import asyncio
import hashlib
import json
from typing import Any, Self

import httpx
from botocore.exceptions import ClientError

from rag_fiscal import ingest, worker
from rag_fiscal.aws_clients import DocumentIngestEvent


def _make_client_error(code: str, message: str = "error") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, "TestOp")


class FakeStreamingBody:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


class FakeS3Client:
    def __init__(self, objects: dict[tuple[str, str], bytes] | None = None) -> None:
        self.objects = objects or {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise _make_client_error("NoSuchKey", f"Missing {Key}")
        return {"Body": FakeStreamingBody(self.objects[(Bucket, Key)])}


class FakeSQSClient:
    def __init__(self, messages: list[dict[str, Any]] | None = None) -> None:
        self.queue_url = "http://localhost:4566/000000000000/rag-fiscal-ingest-queue"
        self.dlq_url = "http://localhost:4566/000000000000/rag-fiscal-ingest-dlq"
        self.messages = list(messages or [])
        self.receive_calls: list[dict[str, Any]] = []
        self.deleted_handles: list[tuple[str, str]] = []
        self.visibility_changes: list[tuple[str, str, int]] = []
        self.dlq_messages: list[dict[str, Any]] = []

    def get_queue_url(self, *, QueueName: str) -> dict[str, str]:
        if "dlq" in QueueName:
            return {"QueueUrl": self.dlq_url}
        return {"QueueUrl": self.queue_url}

    def receive_message(self, **kwargs: Any) -> dict[str, Any]:
        self.receive_calls.append(kwargs)
        if not self.messages:
            return {}
        max_n = kwargs.get("MaxNumberOfMessages", 1)
        batch = self.messages[:max_n]
        self.messages = self.messages[max_n:]
        return {"Messages": batch}

    def delete_message(self, *, QueueUrl: str, ReceiptHandle: str) -> dict[str, Any]:
        self.deleted_handles.append((QueueUrl, ReceiptHandle))
        return {}

    def change_message_visibility(
        self, *, QueueUrl: str, ReceiptHandle: str, VisibilityTimeout: int
    ) -> dict[str, Any]:
        self.visibility_changes.append((QueueUrl, ReceiptHandle, VisibilityTimeout))
        return {}

    def send_message(self, *, QueueUrl: str, MessageBody: str) -> dict[str, str]:
        self.dlq_messages.append({"QueueUrl": QueueUrl, "MessageBody": MessageBody})
        return {"MessageId": f"dlq-msg-{len(self.dlq_messages)}"}


class FakeCursor:
    def __init__(self, db_state: dict[str, Any], event_log: list[str]) -> None:
        self.db_state = db_state
        self.event_log = event_log
        self._last_result: Any = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> None:
        normalized = " ".join(query.split())
        if "SELECT id, content_hash FROM documents WHERE source = %s" in normalized:
            source = params[0]
            doc = self.db_state["docs"].get(source)
            self._last_result = (doc["id"], doc["content_hash"]) if doc else None
        elif "INSERT INTO documents" in normalized:
            source, title, content_hash = params
            doc_id = self.db_state["next_id"]
            self.db_state["next_id"] += 1
            self.db_state["docs"][source] = {
                "id": doc_id,
                "title": title,
                "content_hash": content_hash,
                "chunks": [],
            }
            self._last_result = (doc_id,)
            self.db_state["current_doc_source"] = source
        elif "UPDATE documents" in normalized:
            title, content_hash, doc_id = params
            for doc in self.db_state["docs"].values():
                if doc["id"] == doc_id:
                    doc["title"] = title
                    doc["content_hash"] = content_hash
        elif "DELETE FROM document_chunks" in normalized:
            doc_id = params[0]
            for doc in self.db_state["docs"].values():
                if doc["id"] == doc_id:
                    doc["chunks"] = []

    def executemany(self, _query: str, rows: list[tuple[Any, ...]]) -> None:
        self.event_log.append("db.executemany")
        for doc in self.db_state["docs"].values():
            if rows and doc["id"] == rows[0][0]:
                doc["chunks"].extend(rows)

    def fetchone(self) -> Any:
        return self._last_result


class FakeConnection:
    def __init__(self, db_state: dict[str, Any], event_log: list[str]) -> None:
        self.db_state = db_state
        self.event_log = event_log
        self.committed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def cursor(self) -> FakeCursor:
        return FakeCursor(self.db_state, self.event_log)

    def commit(self) -> None:
        self.committed = True
        self.event_log.append("db.commit")


def _new_db_state() -> dict[str, Any]:
    return {"next_id": 1, "docs": {}}


def _sample_event(*, source: str = "norma.md", text: str = "# Norma\nTexto fiscal.") -> tuple[bytes, str]:
    raw = text.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    event = DocumentIngestEvent(
        event_id="evt-1",
        bucket="rag-fiscal-documents",
        key=f"documents/{digest[:12]}_{source}",
        source=source,
        title="Norma",
        content_hash=digest,
        uploaded_at="2026-12-04T20:00:00Z",
    )
    return raw, event.model_dump_json()


def test_worker_happy_path_commits_before_sqs_delete(monkeypatch) -> None:
    raw, body_json = _sample_event()
    digest = hashlib.sha256(raw).hexdigest()
    key = f"documents/{digest[:12]}_norma.md"
    event_log: list[str] = []
    db_state = _new_db_state()

    s3 = FakeS3Client({("rag-fiscal-documents", key): raw})
    sqs = FakeSQSClient(
        [
            {
                "MessageId": "m-1",
                "ReceiptHandle": "rh-1",
                "Body": body_json,
                "Attributes": {"ApproximateReceiveCount": "1"},
            }
        ]
    )

    orig_delete = sqs.delete_message

    def tracked_delete(**kwargs: Any) -> dict[str, Any]:
        event_log.append("sqs.delete_message")
        return orig_delete(**kwargs)

    sqs.delete_message = tracked_delete  # type: ignore[method-assign]
    monkeypatch.setattr(ingest, "embed_texts", lambda texts: [[0.1] * 4 for _ in texts])

    outcomes = asyncio.run(
        worker.poll_once(
            s3_client=s3,
            sqs_client=sqs,
            conn_factory=lambda: FakeConnection(db_state, event_log),
            max_messages=5,
            wait_time_seconds=0,
        )
    )

    assert outcomes == ["processed"]
    assert sqs.receive_calls[0]["MessageSystemAttributeNames"] == ["ApproximateReceiveCount"]
    assert "norma.md" in db_state["docs"]
    assert len(db_state["docs"]["norma.md"]["chunks"]) == 1
    assert event_log == ["db.executemany", "db.commit", "sqs.delete_message"]
    assert sqs.deleted_handles == [(sqs.queue_url, "rh-1")]


def test_worker_idempotent_redelivery_skips_embed_texts(monkeypatch) -> None:
    raw, body_json = _sample_event()
    digest = hashlib.sha256(raw).hexdigest()
    key = f"documents/{digest[:12]}_norma.md"
    event_log: list[str] = []
    db_state = {
        "next_id": 2,
        "docs": {
            "norma.md": {
                "id": 1,
                "title": "Norma",
                "content_hash": digest,
                "chunks": [(1, 0, "# Norma\nTexto fiscal.", [0.1] * 4)],
            }
        },
    }

    s3 = FakeS3Client({("rag-fiscal-documents", key): raw})
    sqs = FakeSQSClient(
        [
            {
                "MessageId": "m-dup",
                "ReceiptHandle": "rh-dup",
                "Body": body_json,
                "Attributes": {"ApproximateReceiveCount": "2"},
            }
        ]
    )

    embed_calls = 0

    def fail_if_called(_texts: list[str]) -> list[list[float]]:
        nonlocal embed_calls
        embed_calls += 1
        raise AssertionError("embed_texts não deve ser chamado para hash já indexado")

    monkeypatch.setattr(ingest, "embed_texts", fail_if_called)

    outcomes = asyncio.run(
        worker.poll_once(
            s3_client=s3,
            sqs_client=sqs,
            conn_factory=lambda: FakeConnection(db_state, event_log),
            wait_time_seconds=0,
        )
    )

    assert outcomes == ["idempotent"]
    assert embed_calls == 0
    assert sqs.deleted_handles == [(sqs.queue_url, "rh-dup")]
    assert sqs.dlq_messages == []


def test_worker_transient_failure_retries_below_max_receive_count() -> None:
    _, body_json = _sample_event()
    s3 = FakeS3Client()  # NoSuchKey
    sqs = FakeSQSClient()

    outcome = asyncio.run(
        worker.process_sqs_message(
            {
                "MessageId": "m-retry",
                "ReceiptHandle": "rh-retry",
                "Body": body_json,
                "Attributes": {"ApproximateReceiveCount": "2"},
            },
            s3_client=s3,
            sqs_client=sqs,
            queue_url=sqs.queue_url,
            dlq_url=sqs.dlq_url,
            conn_factory=lambda: FakeConnection(_new_db_state(), []),
            max_receive_count=3,
        )
    )

    assert outcome == "retry"
    assert sqs.deleted_handles == []
    assert sqs.dlq_messages == []
    assert len(sqs.visibility_changes) == 1
    assert sqs.visibility_changes[0][0] == sqs.queue_url
    assert sqs.visibility_changes[0][1] == "rh-retry"


def test_worker_sends_to_dlq_when_max_receive_count_reached() -> None:
    _, body_json = _sample_event()
    s3 = FakeS3Client()  # NoSuchKey
    sqs = FakeSQSClient()

    outcome = asyncio.run(
        worker.process_sqs_message(
            {
                "MessageId": "m-max",
                "ReceiptHandle": "rh-max",
                "Body": body_json,
                "Attributes": {"ApproximateReceiveCount": "3"},
            },
            s3_client=s3,
            sqs_client=sqs,
            queue_url=sqs.queue_url,
            dlq_url=sqs.dlq_url,
            conn_factory=lambda: FakeConnection(_new_db_state(), []),
            max_receive_count=3,
        )
    )

    assert outcome == "dlq"
    assert sqs.deleted_handles == [(sqs.queue_url, "rh-max")]
    assert len(sqs.dlq_messages) == 1
    dlq_payload = json.loads(sqs.dlq_messages[0]["MessageBody"])
    assert dlq_payload["original_body"] == body_json
    assert dlq_payload["receive_count"] == 3
    assert "NoSuchKey" in dlq_payload["error"]
    assert dlq_payload["failed_at"].endswith("Z")


def test_worker_poison_pill_invalid_json_or_missing_fields_goes_to_dlq_immediately() -> None:
    s3 = FakeS3Client()
    sqs = FakeSQSClient()

    outcome_bad_json = asyncio.run(
        worker.process_sqs_message(
            {
                "MessageId": "m-bad-json",
                "ReceiptHandle": "rh-bad-json",
                "Body": "{not-json",
                "Attributes": {"ApproximateReceiveCount": "1"},
            },
            s3_client=s3,
            sqs_client=sqs,
            queue_url=sqs.queue_url,
            dlq_url=sqs.dlq_url,
            conn_factory=lambda: FakeConnection(_new_db_state(), []),
            max_receive_count=3,
        )
    )

    outcome_missing = asyncio.run(
        worker.process_sqs_message(
            {
                "MessageId": "m-missing",
                "ReceiptHandle": "rh-missing",
                "Body": json.dumps({"bucket": "b"}),
                "Attributes": {"ApproximateReceiveCount": "1"},
            },
            s3_client=s3,
            sqs_client=sqs,
            queue_url=sqs.queue_url,
            dlq_url=sqs.dlq_url,
            conn_factory=lambda: FakeConnection(_new_db_state(), []),
            max_receive_count=3,
        )
    )

    assert outcome_bad_json == "dlq"
    assert outcome_missing == "dlq"
    assert sqs.deleted_handles == [
        (sqs.queue_url, "rh-bad-json"),
        (sqs.queue_url, "rh-missing"),
    ]
    assert len(sqs.dlq_messages) == 2


def test_worker_empty_s3_document_goes_to_dlq_without_db_write() -> None:
    raw, body_json = _sample_event(text="   \n\t  ")
    digest = hashlib.sha256(raw).hexdigest()
    key = f"documents/{digest[:12]}_norma.md"
    db_state = _new_db_state()

    s3 = FakeS3Client({("rag-fiscal-documents", key): raw})
    sqs = FakeSQSClient()

    outcome = asyncio.run(
        worker.process_sqs_message(
            {
                "MessageId": "m-empty",
                "ReceiptHandle": "rh-empty",
                "Body": body_json,
                "Attributes": {"ApproximateReceiveCount": "1"},
            },
            s3_client=s3,
            sqs_client=sqs,
            queue_url=sqs.queue_url,
            dlq_url=sqs.dlq_url,
            conn_factory=lambda: FakeConnection(db_state, []),
            max_receive_count=3,
        )
    )

    assert outcome == "dlq"
    assert db_state["docs"] == {}
    assert sqs.deleted_handles == [(sqs.queue_url, "rh-empty")]
    assert len(sqs.dlq_messages) == 1


def test_worker_ollama_timeout_retries_and_run_worker_once_processes_batch(monkeypatch) -> None:
    raw1, body1 = _sample_event(source="doc.md", text="# V1\nVersao 1.")
    digest1 = hashlib.sha256(raw1).hexdigest()
    key1 = f"documents/{digest1[:12]}_doc.md"

    raw2, body2 = _sample_event(source="doc.md", text="# V2\nVersao 2 atualizada.")
    digest2 = hashlib.sha256(raw2).hexdigest()
    key2 = f"documents/{digest2[:12]}_doc.md"

    s3 = FakeS3Client(
        {
            ("rag-fiscal-documents", key1): raw1,
            ("rag-fiscal-documents", key2): raw2,
        }
    )
    sqs_retry = FakeSQSClient()

    def raise_timeout(_texts: list[str]) -> list[list[float]]:
        raise httpx.TimeoutException("ollama timeout")

    monkeypatch.setattr(ingest, "embed_texts", raise_timeout)
    retry_outcome = asyncio.run(
        worker.process_sqs_message(
            {
                "MessageId": "m-timeout",
                "ReceiptHandle": "rh-timeout",
                "Body": body1,
                "Attributes": {"ApproximateReceiveCount": "1"},
            },
            s3_client=s3,
            sqs_client=sqs_retry,
            queue_url=sqs_retry.queue_url,
            dlq_url=sqs_retry.dlq_url,
            conn_factory=lambda: FakeConnection(_new_db_state(), []),
            max_receive_count=3,
        )
    )
    assert retry_outcome == "retry"
    assert sqs_retry.deleted_handles == []

    monkeypatch.setattr(ingest, "embed_texts", lambda texts: [[0.2] * 4 for _ in texts])
    db_state = _new_db_state()
    sqs_batch = FakeSQSClient(
        [
            {
                "MessageId": "m-b1",
                "ReceiptHandle": "rh-b1",
                "Body": body1,
                "Attributes": {"ApproximateReceiveCount": "1"},
            },
            {
                "MessageId": "m-b2",
                "ReceiptHandle": "rh-b2",
                "Body": body2,
                "Attributes": {"ApproximateReceiveCount": "1"},
            },
        ]
    )

    asyncio.run(
        worker.run_worker(
            once=True,
            max_messages=2,
            s3_client=s3,
            sqs_client=sqs_batch,
            conn_factory=lambda: FakeConnection(db_state, []),
        )
    )
    assert db_state["docs"]["doc.md"]["content_hash"] == digest2
    assert sqs_batch.deleted_handles == [
        (sqs_batch.queue_url, "rh-b1"),
        (sqs_batch.queue_url, "rh-b2"),
    ]
