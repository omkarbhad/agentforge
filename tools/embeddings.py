"""
AgentForge — Embedding Model Wrapper

Provides text embeddings via OpenAI's text-embedding-3-small.
Handles batching and caching for efficiency.
"""

from __future__ import annotations

from functools import lru_cache
from openai import OpenAI
from config.settings import settings


_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.openai_api_key)
    return _client


def get_embedding(text: str, model: str | None = None) -> list[float]:
    """
    Get embedding vector for a single text.

    Args:
        text: Input text to embed
        model: Embedding model (defaults to settings)

    Returns:
        Embedding vector as list of floats
    """
    model = model or settings.embedding_model
    client = _get_client()

    response = client.embeddings.create(
        input=text,
        model=model,
    )

    return response.data[0].embedding


def get_embeddings_batch(
    texts: list[str],
    model: str | None = None,
    batch_size: int = 100,
) -> list[list[float]]:
    """
    Get embeddings for a batch of texts.

    Handles batching to stay within API limits.

    Args:
        texts: List of input texts
        model: Embedding model
        batch_size: Max texts per API call

    Returns:
        List of embedding vectors
    """
    model = model or settings.embedding_model
    client = _get_client()

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(input=batch, model=model)
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings
