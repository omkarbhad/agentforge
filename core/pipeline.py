"""
AgentForge — High-Level Pipeline Runner

Provides a clean interface for running the multi-agent pipeline
with memory integration and LangSmith tracing.
"""

from __future__ import annotations

from rich.console import Console
from langsmith import traceable

from core.state import create_initial_state, AgentState
from core.graph import pipeline
from tools.memory import add_memory, search_memory

console = Console()


@traceable(name="agentforge_query")
def run_query(
    query: str,
    user_id: str = "default",
    chat_history: list[dict] | None = None,
    use_memory: bool = True,
) -> dict:
    """
    Run a query through the full AgentForge pipeline.

    Integrates:
    - mem0 memory retrieval for context
    - LangGraph state machine execution
    - Post-query memory storage

    Args:
        query: User's research question
        user_id: User ID for memory scoping
        chat_history: Previous conversation turns
        use_memory: Whether to use mem0 memory

    Returns:
        Dict with response, sources, confidence, verification status
    """
    # Retrieve relevant memories
    memory_context = ""
    if use_memory:
        memories = search_memory(query, user_id=user_id, limit=3)
        if memories:
            memory_parts = [m.get("memory", "") for m in memories if m.get("memory")]
            if memory_parts:
                memory_context = "Relevant context from previous conversations:\n" + "\n".join(memory_parts)

    # Augment query with memory if available
    augmented_query = query
    if memory_context:
        augmented_query = f"{query}\n\n{memory_context}"

    # Create initial state and run pipeline
    state = create_initial_state(
        query=augmented_query,
        chat_history=chat_history,
    )

    final_state: AgentState = pipeline.invoke(state)

    # Store conversation in memory
    if use_memory:
        add_memory(
            messages=[
                {"role": "user", "content": query},
                {"role": "assistant", "content": final_state.get("response", "")},
            ],
            user_id=user_id,
        )

    # Build response
    result = {
        "response": final_state.get("response", ""),
        "sources": final_state.get("sources", []),
        "confidence": final_state.get("confidence", 0.0),
        "is_verified": final_state.get("is_verified", False),
        "retry_count": final_state.get("retry_count", 0),
    }

    if final_state.get("verification"):
        v = final_state["verification"]
        result["verification"] = {
            "faithfulness_score": v.faithfulness_score,
            "total_claims": len(v.claims),
            "supported_claims": len(v.supported_claims),
            "unsupported_claims": len(v.unsupported_claims),
        }

    return result
