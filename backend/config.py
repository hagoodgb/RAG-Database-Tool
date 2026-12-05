"""
Config module: Basic configuration for AI connection
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).parent.parent

# Config is read from these files, in order; later files override earlier ones,
# and real environment variables override both. Missing files are ignored.
#   1. <project>/.env             - the usual place (copy .env.example to it)
#   2. ~/.config/rag-db/.env      - optional, keeps secrets outside the project folder
ENV_FILES = (
    str(BASE_DIR / ".env"),
    str(Path.home() / ".config" / "rag-db" / ".env"),
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILES, env_file_encoding="utf-8")

    # Server / access control
    host: str = "127.0.0.1"  # loopback = this machine only
    port: int = 8000
    debug: bool = False  # True = auto-reload on code changes (development only)
    # Shared secret for /api/*. Required if HOST is reachable from other machines.
    api_token: str = ""
    # Comma-separated browser origins allowed to call the API cross-origin.
    # Empty = only the app's own localhost origins.
    cors_origins: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        configured = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        if configured:
            return configured
        return [
            f"http://localhost:{self.port}",
            f"http://127.0.0.1:{self.port}",
            f"http://[::1]:{self.port}",
        ]

    # Paths
    db_path: str = str(BASE_DIR / "data" / "sample.db")
    chroma_path: str = str(BASE_DIR / "chroma_store")

    # Embedding model (runs locally, no API key needed)
    embedding_model: str = "all-MiniLM-L6-v2"

    # RAG settings
    rag_top_k: int = 8  # chunks retrieved per query
    rag_collection_name: str = "db_rag"
    # Per-table cap on rows embedded (the rest are skipped, with a warning)
    rag_max_rows_per_table: int = 10_000

    # Keyword grounding (table rows injected into the prompt as "verified SQL results")
    grounding_max_tables: int = 3  # tables injected per question
    grounding_max_rows: int = 50  # rows per table; larger tables are marked TRUNCATED
    grounding_max_chars: int = 12000  # total size of the grounding block

    # Text-to-SQL step (the LLM writes a query for the question; see ai_connector.py)
    text_to_sql_attempts: int = 2  # total tries; later tries are shown the previous error
    # Tokens for the SQL reply. For "thinking" models this also covers their reasoning,
    # so too little gets the reply cut off. A cut-off reply is retried with double.
    text_to_sql_max_tokens: int = 2048
    # OpenRouter only: "none", "minimal", "low", "medium" or "high". Empty = don't send.
    # Lower effort makes thinking models answer SQL questions faster and cheaper.
    text_to_sql_reasoning_effort: str = ""
    # Show the LLM the possible values of low-cardinality text columns (0 = off)
    schema_value_hints_max_distinct: int = 15
    schema_value_hints_max_table_rows: int = 50_000
    text_to_sql_timeout_seconds: float = 60.0

    # SQL guard rails (apply to the SQL panel and LLM-generated queries)
    sql_max_rows: int = 1000  # rows returned per query; extra rows are dropped
    sql_timeout_seconds: float = 5.0  # wall-clock limit per query

    # Chat request limits (cost control; the UI sends the whole conversation each time)
    chat_max_query_chars: int = 2000  # longer questions are rejected (HTTP 422)
    chat_history_messages: int = 20  # only the most recent N messages are sent on
    chat_max_message_chars: int = 4000  # each history message is clipped to this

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


settings = Settings()
