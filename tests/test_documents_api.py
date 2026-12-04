import hashlib
import json
from typing import Any

from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from rag_fiscal import api, aws_clients
from rag_fiscal.config import settings


def _make_client_error(code: str = "InternalError", message: str = "boom") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, "TestOp")


class FakeS3Client:
    def __init__(self, *, fail_put: bool = False) -> None:
        self.buckets: set[str] = set()
        self.objects: dict[tuple[str, str], bytes] = {}
        self.calls: list[str] = []
        self.fail_put = fail_put

    def head_bucket(self, *, Bucket: str) -> dict[str, Any]:
        if Bucket not in self.buckets:
            raise _make_client_error("404", "Not Found")
        return {}

    def create_bucket(self, *, Bucket: str, **_kwargs: Any) -> dict[str, Any]:
        self.buckets.add(Bucket)
        return {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kwargs: Any) -> dict[str, Any]:
        self.calls.append("s3.put_object")
        if self.fail_put:
            raise _make_client_error("AccessDenied", "aws_secret_access_key=secret-leak")
        self.objects[(Bucket, Key)] = Body
        return {"ETag": "etag-1"}


class FakeSQSClient:
    def __init__(self, *, fail_send: bool = False, call_log: list[str] | None = None) -> None:
        self.queues: dict[str, dict[str, str]] = {}
        self.sent_messages: list[dict[str, Any]] = []
        self.fail_send = fail_send
        self.calls = call_log if call_log is not None else []

    def create_queue(
        self, *, QueueName: str, Attributes: dict[str, str] | None = None
    ) -> dict[str, str]:
        url = f"http://localhost:4566/000000000000/{QueueName}"
        if QueueName not in self.queues:
            self.queues[QueueName] = {
                "QueueUrl": url,
                "QueueArn": f"arn:aws:sqs:us-east-1:000000000000:{QueueName}",
            }
        if Attributes:
            self.queues[QueueName].update(Attributes)
        return {"QueueUrl": url}

    def get_queue_url(self, *, QueueName: str) -> dict[str, str]:
        if QueueName not in self.queues:
            raise _make_client_error("AWS.SimpleQueueService.NonExistentQueue", "Missing")
        return {"QueueUrl": self.queues[QueueName]["QueueUrl"]}

    def get_queue_attributes(
        self, *, QueueUrl: str, AttributeNames: list[str]
    ) -> dict[str, dict[str, str]]:
        name = QueueUrl.rsplit("/", 1)[-1]
        attrs = self.queues[name]
        return {"Attributes": {k: attrs[k] for k in AttributeNames if k in attrs}}

    def set_queue_attributes(self, *, QueueUrl: str, Attributes: dict[str, str]) -> dict[str, Any]:
        name = QueueUrl.rsplit("/", 1)[-1]
        self.queues[name].update(Attributes)
        return {}

    def send_message(self, *, QueueUrl: str, MessageBody: str) -> dict[str, str]:
        self.calls.append("sqs.send_message")
        if self.fail_send:
            raise _make_client_error("ServiceUnavailable", "internal_endpoint=http://secret")
        msg_id = f"msg-{len(self.sent_messages) + 1}"
        self.sent_messages.append({"QueueUrl": QueueUrl, "MessageBody": MessageBody, "Id": msg_id})
        return {"MessageId": msg_id}


class FakeSecretsClient:
    def __init__(self, *, fail_get: bool = False) -> None:
        self.secrets: dict[str, str] = {}
        self.fail_get = fail_get
        self.get_calls = 0

    def create_secret(self, *, Name: str, SecretString: str) -> dict[str, str]:
        if Name in self.secrets:
            raise _make_client_error("ResourceExistsException", "Already exists")
        self.secrets[Name] = SecretString
        return {"Name": Name}

    def put_secret_value(self, *, SecretId: str, SecretString: str) -> dict[str, str]:
        self.secrets[SecretId] = SecretString
        return {"Name": SecretId}

    def get_secret_value(self, *, SecretId: str) -> dict[str, str]:
        self.get_calls += 1
        if self.fail_get or SecretId not in self.secrets:
            raise _make_client_error("ResourceNotFoundException", "Missing secret")
        return {"SecretString": self.secrets[SecretId]}


def _wire_fake_aws(monkeypatch, *, s3: FakeS3Client, sqs: FakeSQSClient) -> None:
    sqs.create_queue(QueueName=settings.sqs_queue_name)
    monkeypatch.setattr(aws_clients, "get_s3_client", lambda: s3)
    monkeypatch.setattr(aws_clients, "get_sqs_client", lambda: sqs)


def test_ensure_localstack_resources_is_idempotent() -> None:
    s3 = FakeS3Client()
    sqs = FakeSQSClient()
    secrets = FakeSecretsClient()

    first = aws_clients.ensure_localstack_resources(
        s3_client=s3, sqs_client=sqs, secrets_client=secrets
    )
    second = aws_clients.ensure_localstack_resources(
        s3_client=s3, sqs_client=sqs, secrets_client=secrets
    )

    assert first["bucket"] == settings.s3_bucket_name
    assert second["bucket"] == settings.s3_bucket_name
    assert settings.s3_bucket_name in s3.buckets
    assert settings.sqs_dlq_name in sqs.queues
    assert settings.sqs_queue_name in sqs.queues

    redrive = json.loads(sqs.queues[settings.sqs_queue_name]["RedrivePolicy"])
    assert redrive["deadLetterTargetArn"] == sqs.queues[settings.sqs_dlq_name]["QueueArn"]
    assert str(redrive["maxReceiveCount"]) == "3"

    secret_data = json.loads(secrets.secrets[settings.aws_secret_name])
    assert secret_data["database_url"] == settings.database_url
    assert secret_data["ollama_base_url"] == settings.ollama_base_url


def test_get_runtime_secret_disabled_and_enabled(monkeypatch) -> None:
    secrets = FakeSecretsClient()
    secrets.secrets[settings.aws_secret_name] = json.dumps(
        {
            "database_url": "postgresql://from-secret:5433/db",
            "ollama_base_url": "http://ollama-secret:11434",
        }
    )

    monkeypatch.setattr(settings, "use_secrets_manager", False)
    fallback = aws_clients.get_runtime_secret(secrets_client=secrets)
    assert fallback["database_url"] == settings.database_url
    assert secrets.get_calls == 0

    monkeypatch.setattr(settings, "use_secrets_manager", True)
    loaded = aws_clients.get_runtime_secret(secrets_client=secrets)
    assert loaded["database_url"] == "postgresql://from-secret:5433/db"
    assert loaded["ollama_base_url"] == "http://ollama-secret:11434"
    assert secrets.get_calls == 1

    failing = FakeSecretsClient(fail_get=True)
    safe_fallback = aws_clients.get_runtime_secret(secrets_client=failing)
    assert safe_fallback["database_url"] == settings.database_url


def test_post_documents_happy_path_md_and_order_s3_before_sqs(monkeypatch) -> None:
    call_log: list[str] = []
    s3 = FakeS3Client()
    s3.calls = call_log
    sqs = FakeSQSClient(call_log=call_log)
    _wire_fake_aws(monkeypatch, s3=s3, sqs=sqs)

    client = TestClient(api.app)
    raw_content = b"# Norma ISS\n\nAliquota minima de 2%.\n"
    expected_hash = hashlib.sha256(raw_content).hexdigest()
    expected_key = f"documents/{expected_hash[:12]}_norma_iss.md"

    response = client.post(
        "/documents",
        files={"file": ("norma_iss.md", raw_content, "text/markdown")},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["source"] == "norma_iss.md"
    assert body["title"] == "Norma ISS"
    assert body["content_hash"] == expected_hash
    assert body["s3_bucket"] == settings.s3_bucket_name
    assert body["s3_key"] == expected_key
    assert body["sqs_message_id"] == "msg-1"
    assert body["event_id"]

    assert call_log == ["s3.put_object", "sqs.send_message"]
    assert s3.objects[(settings.s3_bucket_name, expected_key)] == raw_content

    event = json.loads(sqs.sent_messages[0]["MessageBody"])
    assert event["event_id"] == body["event_id"]
    assert event["event_type"] == "document.uploaded"
    assert event["bucket"] == settings.s3_bucket_name
    assert event["key"] == expected_key
    assert event["source"] == "norma_iss.md"
    assert event["title"] == "Norma ISS"
    assert event["content_hash"] == expected_hash
    assert event["uploaded_at"].endswith("Z")


def test_post_documents_txt_and_windows_path_sanitization(monkeypatch) -> None:
    s3 = FakeS3Client()
    sqs = FakeSQSClient()
    _wire_fake_aws(monkeypatch, s3=s3, sqs=sqs)

    client = TestClient(api.app)

    res_win = client.post(
        "/documents",
        files={"file": (r"C:\tmp\sub\13_nova_norma.txt", b"Texto plano da norma.", "text/plain")},
        data={"title": "Título Customizado"},
    )
    assert res_win.status_code == 202
    assert res_win.json()["source"] == "13_nova_norma.txt"
    assert res_win.json()["title"] == "Título Customizado"

    res_trav = client.post(
        "/documents",
        files={"file": ("../../etc/passwd.md", b"Conteudo seguro.", "text/markdown")},
    )
    assert res_trav.status_code == 202
    assert res_trav.json()["source"] == "passwd.md"
    assert res_trav.json()["title"] == "passwd"


def test_post_documents_rejects_invalid_extension_empty_utf8_and_oversized(monkeypatch) -> None:
    s3 = FakeS3Client()
    sqs = FakeSQSClient()
    _wire_fake_aws(monkeypatch, s3=s3, sqs=sqs)

    client = TestClient(api.app)

    bad_ext = client.post(
        "/documents",
        files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["detail"] == "Formato não suportado. Envie arquivos .md ou .txt."

    empty_file = client.post(
        "/documents",
        files={"file": ("vazio.md", b"   \n\t  ", "text/markdown")},
    )
    assert empty_file.status_code == 400

    bad_utf8 = client.post(
        "/documents",
        files={"file": ("bin.txt", b"\xff\xfe\x00\x81", "text/plain")},
    )
    assert bad_utf8.status_code == 400

    oversized = client.post(
        "/documents",
        files={"file": ("grande.md", b"a" * (5 * 1024 * 1024 + 1), "text/markdown")},
    )
    assert oversized.status_code == 413
    assert len(s3.objects) == 0
    assert len(sqs.sent_messages) == 0

    exact_limit = client.post(
        "/documents",
        files={"file": ("limite.txt", b"a" * (5 * 1024 * 1024), "text/plain")},
    )
    assert exact_limit.status_code == 202

    dot_name = client.post(
        "/documents",
        files={"file": ("../..", b"texto", "text/plain")},
    )
    assert dot_name.status_code == 400


def test_aws_clients_bootstrap_cli(monkeypatch, capsys) -> None:
    called = False

    def fake_ensure() -> dict[str, str]:
        nonlocal called
        called = True
        return {"bucket": "rag-fiscal-documents"}

    monkeypatch.setattr(aws_clients, "ensure_localstack_resources", fake_ensure)
    monkeypatch.setattr("sys.argv", ["rag_fiscal.aws_clients", "--bootstrap"])
    aws_clients.main()

    captured = capsys.readouterr()
    assert called is True
    assert json.loads(captured.out)["bucket"] == "rag-fiscal-documents"


def test_post_documents_s3_failure_prevents_sqs_and_returns_503(monkeypatch) -> None:
    s3 = FakeS3Client(fail_put=True)
    sqs = FakeSQSClient()
    _wire_fake_aws(monkeypatch, s3=s3, sqs=sqs)

    client = TestClient(api.app)
    resp = client.post(
        "/documents",
        files={"file": ("norma.md", b"# Norma\nTexto", "text/markdown")},
    )

    assert resp.status_code == 503
    assert "secret" not in resp.json()["detail"].lower()
    assert len(sqs.sent_messages) == 0


def test_post_documents_sqs_failure_returns_503(monkeypatch) -> None:
    s3 = FakeS3Client()
    sqs = FakeSQSClient(fail_send=True)
    _wire_fake_aws(monkeypatch, s3=s3, sqs=sqs)

    client = TestClient(api.app)
    resp = client.post(
        "/documents",
        files={"file": ("norma.md", b"# Norma\nTexto", "text/markdown")},
    )

    assert resp.status_code == 503
    assert "internal_endpoint" not in resp.json()["detail"].lower()
