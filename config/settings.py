"""
AgentForge — Configuration

All settings loaded from environment variables with sensible defaults.
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    # --- LLM Providers ---
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # --- Vector Store (Qdrant) ---
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: str = Field(default="", alias="QDRANT_API_KEY")
    qdrant_collection: str = Field(default="research", alias="QDRANT_COLLECTION")

    # --- Web Search ---
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")

    # --- Memory ---
    mem0_api_key: str = Field(default="", alias="MEM0_API_KEY")

    # --- LangSmith Tracing ---
    langchain_tracing_v2: bool = Field(default=True, alias="LANGCHAIN_TRACING_V2")
    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")
    langchain_project: str = Field(default="agentforge", alias="LANGCHAIN_PROJECT")

    # --- Model Defaults ---
    default_llm: str = Field(default="claude-sonnet-4-20250514", alias="DEFAULT_LLM")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=1536, alias="EMBEDDING_DIM")

    # --- Pipeline Settings ---
    max_retrieval_docs: int = 10
    chunk_size: int = 512
    chunk_overlap: int = 50
    similarity_top_k: int = 5
    faithfulness_threshold: float = 0.7
    max_verification_retries: int = 2
    temperature: float = 0.1

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
