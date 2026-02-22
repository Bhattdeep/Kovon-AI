"""
Configuration settings for Kovon AI Matching Engine.
All values can be overridden via environment variables.
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Embedding model – using a lightweight but highly accurate sentence-transformer
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ChromaDB persistence directory
    CHROMA_PERSIST_DIR: str = "./chroma_data"

    # SQLite database URL (async)
    DATABASE_URL: str = "sqlite+aiosqlite:///./kovon.db"

    # Number of top candidates to return per match
    TOP_K_CANDIDATES: int = 5

    # Optional: OpenAI API key (if using OpenAI embeddings instead)
    OPENAI_API_KEY: str = ""

    # Optional: use OpenAI embeddings
    USE_OPENAI_EMBEDDINGS: bool = False

    # LLM explanation model (OpenAI or local)
    EXPLANATION_MODEL: str = "gpt-3.5-turbo"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
