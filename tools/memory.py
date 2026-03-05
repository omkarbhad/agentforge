"""
AgentForge — mem0 Memory Integration

Persistent conversational memory that survives across sessions.
Tracks user preferences, entity relationships, and episodic memory.

mem0 automatically:
- Extracts entities and relationships from conversations
- Stores and retrieves relevant memories for context
- Handles memory consolidation and deduplication
"""

from __future__ import annotations

from mem0 import Memory
from config.settings import settings


_memory: Memory | None = None


def get_memory() -> Memory:
    """Get or initialize mem0 memory instance."""
    global _memory
    if _memory is None:
        config = {
            "llm": {
                "provider": "litellm",
                "config": {"model": settings.default_llm},
            },
            "embedder": {
                "provider": "openai",
                "config": {"model": settings.embedding_model},
            },
        }

        # Use mem0 cloud if API key provided, otherwise local
        if settings.mem0_api_key:
            _memory = Memory.from_config(
                config, api_key=settings.mem0_api_key
            )
        else:
            _memory = Memory.from_config(config)

    return _memory


def add_memory(
    messages: list[dict],
    user_id: str = "default",
    metadata: dict | None = None,
) -> dict:
    """
    Add conversation messages to memory.

    Args:
        messages: List of {"role": str, "content": str} messages
        user_id: User identifier for memory scoping
        metadata: Optional metadata to attach

    Returns:
        mem0 add result with memory IDs
    """
    memory = get_memory()
    return memory.add(messages, user_id=user_id, metadata=metadata or {})


def search_memory(
    query: str,
    user_id: str = "default",
    limit: int = 5,
) -> list[dict]:
    """
    Search relevant memories for a query.

    Args:
        query: Search query
        user_id: User identifier
        limit: Max memories to return

    Returns:
        List of relevant memory entries
    """
    memory = get_memory()
    results = memory.search(query, user_id=user_id, limit=limit)
    return results.get("results", []) if isinstance(results, dict) else results


def get_all_memories(user_id: str = "default") -> list[dict]:
    """Get all stored memories for a user."""
    memory = get_memory()
    results = memory.get_all(user_id=user_id)
    return results.get("results", []) if isinstance(results, dict) else results
