"""
AgentForge — Qdrant Vector Store Operations

Handles document indexing and semantic search against Qdrant.
Uses HNSW indexing for fast approximate nearest neighbor search.
Supports metadata filtering for scoped retrieval.
"""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
import uuid

from core.state import RetrievedDocument
from tools.embeddings import get_embedding
from config.settings import settings


def get_client() -> QdrantClient:
    """Get Qdrant client instance."""
    if settings.qdrant_api_key:
        return QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )
    return QdrantClient(url=settings.qdrant_url)


def ensure_collection(collection: str) -> None:
    """Create collection if it doesn't exist."""
    client = get_client()
    collections = [c.name for c in client.get_collections().collections]

    if collection not in collections:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(
                size=settings.embedding_dim,
                distance=Distance.COSINE,
            ),
        )


def index_documents(
    documents: list[dict],
    collection: str | None = None,
) -> int:
    """
    Index documents into Qdrant.

    Args:
        documents: List of {"content": str, "source": str, "metadata": dict}
        collection: Collection name (defaults to settings)

    Returns:
        Number of documents indexed
    """
    collection = collection or settings.qdrant_collection
    ensure_collection(collection)
    client = get_client()

    points = []
    for doc in documents:
        embedding = get_embedding(doc["content"])
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "content": doc["content"],
                "source": doc.get("source", "unknown"),
                **doc.get("metadata", {}),
            },
        )
        points.append(point)

    # Batch upsert
    batch_size = 100
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=collection,
            points=points[i : i + batch_size],
        )

    return len(points)


def search_qdrant(
    query: str,
    collection: str | None = None,
    top_k: int = 5,
    score_threshold: float = 0.3,
    metadata_filter: dict | None = None,
) -> list[RetrievedDocument]:
    """
    Semantic search against Qdrant collection.

    Args:
        query: Search query text
        collection: Collection name
        top_k: Number of results to return
        score_threshold: Minimum similarity score
        metadata_filter: Optional metadata filter {"key": "value"}

    Returns:
        List of RetrievedDocument sorted by relevance
    """
    collection = collection or settings.qdrant_collection
    client = get_client()

    query_embedding = get_embedding(query)

    # Build optional filter
    qdrant_filter = None
    if metadata_filter:
        conditions = [
            FieldCondition(key=k, match=MatchValue(value=v))
            for k, v in metadata_filter.items()
        ]
        qdrant_filter = Filter(must=conditions)

    results = client.search(
        collection_name=collection,
        query_vector=query_embedding,
        limit=top_k,
        score_threshold=score_threshold,
        query_filter=qdrant_filter,
    )

    documents = []
    for hit in results:
        doc = RetrievedDocument(
            content=hit.payload.get("content", ""),
            source=hit.payload.get("source", "unknown"),
            score=hit.score,
            metadata={k: v for k, v in hit.payload.items() if k not in ("content", "source")},
        )
        documents.append(doc)

    return documents
