from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/ake"

    # Local embeddings & reranker
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embed_dim: int = 1024
    device: str = "cpu"

    # Chunking parameters (words approximated ~0.75 tokens/word)
    parent_max_tokens: int = 1400
    child_max_tokens: int = 280
    child_overlap_tokens: int = 45

    # Free-tier LLM routing
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"


@lru_cache
def get_settings() -> Settings:
    return Settings()
