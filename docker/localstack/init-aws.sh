#!/usr/bin/env bash
set -euo pipefail

REGION="${AWS_DEFAULT_REGION:-us-east-1}"
BUCKET_NAME="${S3_BUCKET_NAME:-rag-fiscal-documents}"
DLQ_NAME="${SQS_DLQ_NAME:-rag-fiscal-ingest-dlq}"
QUEUE_NAME="${SQS_QUEUE_NAME:-rag-fiscal-ingest-queue}"
SECRET_NAME="${AWS_SECRET_NAME:-rag-fiscal/config}"
DATABASE_URL_VAL="${DATABASE_URL:-postgresql://postgres:postgres@localhost:5433/rag_fiscal}"
OLLAMA_URL_VAL="${OLLAMA_BASE_URL:-http://localhost:11434}"

echo "[localstack-init] Bootstrapping S3, SQS+DLQ and Secrets Manager in region=${REGION}..."

if ! awslocal s3api head-bucket --bucket "${BUCKET_NAME}" >/dev/null 2>&1; then
  if [ "${REGION}" = "us-east-1" ]; then
    awslocal s3api create-bucket --bucket "${BUCKET_NAME}" >/dev/null
  else
    awslocal s3api create-bucket \
      --bucket "${BUCKET_NAME}" \
      --create-bucket-configuration "LocationConstraint=${REGION}" >/dev/null
  fi
  echo "[localstack-init] Created S3 bucket: ${BUCKET_NAME}"
else
  echo "[localstack-init] S3 bucket already exists: ${BUCKET_NAME}"
fi

DLQ_URL="$(awslocal sqs create-queue --queue-name "${DLQ_NAME}" --query 'QueueUrl' --output text)"
DLQ_ARN="$(awslocal sqs get-queue-attributes \
  --queue-url "${DLQ_URL}" \
  --attribute-names QueueArn \
  --query 'Attributes.QueueArn' \
  --output text)"
echo "[localstack-init] DLQ ready: ${DLQ_NAME} (${DLQ_ARN})"

ATTRS_JSON="{\"RedrivePolicy\":\"{\\\"deadLetterTargetArn\\\":\\\"${DLQ_ARN}\\\",\\\"maxReceiveCount\\\":\\\"3\\\"}\"}"
QUEUE_URL="$(awslocal sqs create-queue --queue-name "${QUEUE_NAME}" --query 'QueueUrl' --output text)"
awslocal sqs set-queue-attributes \
  --queue-url "${QUEUE_URL}" \
  --attributes "${ATTRS_JSON}"
echo "[localstack-init] Queue ready: ${QUEUE_NAME} -> DLQ ${DLQ_NAME}"

SECRET_JSON="{\"database_url\":\"${DATABASE_URL_VAL}\",\"ollama_base_url\":\"${OLLAMA_URL_VAL}\"}"
if awslocal secretsmanager describe-secret --secret-id "${SECRET_NAME}" >/dev/null 2>&1; then
  awslocal secretsmanager put-secret-value \
    --secret-id "${SECRET_NAME}" \
    --secret-string "${SECRET_JSON}" >/dev/null
  echo "[localstack-init] Updated secret: ${SECRET_NAME}"
else
  awslocal secretsmanager create-secret \
    --name "${SECRET_NAME}" \
    --secret-string "${SECRET_JSON}" >/dev/null
  echo "[localstack-init] Created secret: ${SECRET_NAME}"
fi

echo "[localstack-init] Bootstrap completed."
