from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import BaseModel

from rag_fiscal.config import settings

logger = logging.getLogger(__name__)


class DocumentIngestEvent(BaseModel):
    """Contrato de evento JSON publicado na fila SQS após upload no S3."""

    event_id: str
    event_type: str = "document.uploaded"
    bucket: str
    key: str
    source: str
    title: str
    content_hash: str
    uploaded_at: str


def _create_boto_client(service_name: str) -> Any:
    return boto3.client(
        service_name,
        endpoint_url=settings.aws_endpoint_url or None,
        region_name=settings.aws_region,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
    )


def get_s3_client() -> Any:
    return _create_boto_client("s3")


def get_sqs_client() -> Any:
    return _create_boto_client("sqs")


def get_secretsmanager_client() -> Any:
    return _create_boto_client("secretsmanager")


def _ensure_bucket(s3_client: Any, bucket_name: str, region: str) -> None:
    try:
        s3_client.head_bucket(Bucket=bucket_name)
        return
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code not in {"404", "NoSuchBucket", "NotFound"}:
            raise

    try:
        if region == "us-east-1":
            s3_client.create_bucket(Bucket=bucket_name)
        else:
            s3_client.create_bucket(
                Bucket=bucket_name,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code not in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
            raise


def _ensure_sqs_queues(
    sqs_client: Any,
    queue_name: str,
    dlq_name: str,
    max_receive_count: int = 3,
) -> tuple[str, str, str]:
    dlq_url: str = sqs_client.create_queue(QueueName=dlq_name)["QueueUrl"]
    dlq_arn: str = sqs_client.get_queue_attributes(
        QueueUrl=dlq_url,
        AttributeNames=["QueueArn"],
    )["Attributes"]["QueueArn"]

    redrive_policy = json.dumps(
        {
            "deadLetterTargetArn": dlq_arn,
            "maxReceiveCount": str(max_receive_count),
        }
    )

    try:
        queue_url: str = sqs_client.get_queue_url(QueueName=queue_name)["QueueUrl"]
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if "NonExistentQueue" not in code and code != "QueueDoesNotExist":
            raise
        queue_url = sqs_client.create_queue(
            QueueName=queue_name,
            Attributes={"RedrivePolicy": redrive_policy},
        )["QueueUrl"]

    sqs_client.set_queue_attributes(
        QueueUrl=queue_url,
        Attributes={"RedrivePolicy": redrive_policy},
    )
    return queue_url, dlq_url, dlq_arn


def _ensure_secret(secrets_client: Any, secret_name: str, secret_payload: str) -> None:
    try:
        secrets_client.create_secret(Name=secret_name, SecretString=secret_payload)
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code != "ResourceExistsException":
            raise
        secrets_client.put_secret_value(SecretId=secret_name, SecretString=secret_payload)


def ensure_localstack_resources(
    *,
    s3_client: Any | None = None,
    sqs_client: Any | None = None,
    secrets_client: Any | None = None,
) -> dict[str, str]:
    """Cria de forma idempotente bucket S3, fila SQS + DLQ e segredo no Secrets Manager."""
    s3 = s3_client or get_s3_client()
    sqs = sqs_client or get_sqs_client()
    secrets = secrets_client or get_secretsmanager_client()

    _ensure_bucket(s3, settings.s3_bucket_name, settings.aws_region)
    queue_url, dlq_url, dlq_arn = _ensure_sqs_queues(
        sqs,
        settings.sqs_queue_name,
        settings.sqs_dlq_name,
        max_receive_count=3,
    )
    secret_payload = json.dumps(
        {
            "database_url": settings.database_url,
            "ollama_base_url": settings.ollama_base_url,
        }
    )
    _ensure_secret(secrets, settings.aws_secret_name, secret_payload)

    return {
        "bucket": settings.s3_bucket_name,
        "queue_url": queue_url,
        "dlq_url": dlq_url,
        "dlq_arn": dlq_arn,
        "secret_name": settings.aws_secret_name,
    }


def get_runtime_secret(
    secret_name: str | None = None,
    *,
    secrets_client: Any | None = None,
) -> dict[str, str]:
    """Lê segredo de runtime do Secrets Manager com fallback seguro para configurações do `.env`."""
    fallback = {
        "database_url": settings.database_url,
        "ollama_base_url": settings.ollama_base_url,
    }
    if not settings.use_secrets_manager:
        return fallback

    target_secret = secret_name or settings.aws_secret_name
    client = secrets_client or get_secretsmanager_client()
    try:
        response = client.get_secret_value(SecretId=target_secret)
        secret_raw = response.get("SecretString")
        if not secret_raw:
            return fallback
        parsed = json.loads(secret_raw)
        if not isinstance(parsed, dict):
            return fallback
        return {**fallback, **{str(k): str(v) for k, v in parsed.items()}}
    except (ClientError, BotoCoreError, json.JSONDecodeError, ValueError) as exc:
        logger.warning(
            "Falha ao ler segredo '%s' do Secrets Manager; usando fallback do .env (%s).",
            target_secret,
            type(exc).__name__,
        )
        return fallback


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap e utilitários AWS/LocalStack")
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Cria idempotentemente bucket S3, fila SQS + DLQ e segredo no Secrets Manager.",
    )
    args = parser.parse_args()
    if args.bootstrap:
        result = ensure_localstack_resources()
        print(json.dumps(result, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
