from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações da aplicação carregadas de variáveis de ambiente e `.env`."""

    database_url: str = "postgresql://postgres:postgres@localhost:5433/rag_fiscal"
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "bge-m3:latest"
    ollama_chat_model: str = "qwen3:8b"
    chunk_size: int = 600
    chunk_overlap: int = 100

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
