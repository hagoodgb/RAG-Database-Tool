"""
Config module: Basic config for AI connection
"""

from pathlib import Path

from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).parent.parent


class Settings(BaseSettings):
    # Paths
    db_path: str = str(BASE_DIR / "data" / "sample.db")
    chroma_path: str = str(BASE_DIR / "chroma_store")

    # Embedding model (runs locally, no API key needed)
    embedding_model: str = "all-MiniLM-L6-v2"

    # RAG settings
    rag_top_k: int = 8  # chunks retrieved per query
    rag_chunk_size: int = 50  # rows per chunk
    rag_collection_name: str = "db_rag"

    # AI defaults
    ai_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_default_model: str = "llama3.2"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: str = ""
    openrouter_default_model: str = "meta-llama/llama-3.1-8b-instruct:free"

    # Generation
    temperature: float = 0.1
    max_tokens: int = 1024

    class Config:
        env_file = str(BASE_DIR / ".env")
        env_file_encoding = "utf-8"


settings = Settings()
