from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações da aplicação carregadas de variáveis de ambiente e `.env`."""

    database_url: str = "postgresql://postgres:postgres@localhost:5433/rag_fiscal"
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "bge-m3:latest"
    ollama_chat_model: str = "qwen3:8b"
    chunk_size: int = 600
    chunk_overlap: int = 100

    # AWS / LocalStack (Dia 2)
    aws_endpoint_url: str = "http://localhost:4566"
    aws_region: str = "us-east-1"
    aws_access_key_id: str = "test"
    aws_secret_access_key: str = "test"
    s3_bucket_name: str = "rag-fiscal-documents"
    sqs_queue_name: str = "rag-fiscal-ingest-queue"
    sqs_dlq_name: str = "rag-fiscal-ingest-dlq"
    aws_secret_name: str = "rag-fiscal/config"
    use_secrets_manager: bool = False

    # Worker SQS/S3/DLQ (Dia 3)
    worker_poll_wait_seconds: int = 10
    worker_visibility_timeout: int = 30
    worker_max_receive_count: int = 3

    # Reranking CrossEncoder (Dia 5)
    rerank_enabled: bool = True
    rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    rerank_candidate_pool: int = 20
    rerank_fallback_to_rrf: bool = False

    # Prompts e LangGraph Agent (Dia 8)
    prompt_version: str = "v2"
    max_requeries: int = 1

    # Observabilidade Langfuse (Dia 11)
    langfuse_enabled: bool = False
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
