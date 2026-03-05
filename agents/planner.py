"""
AgentForge — Planner Agent

Decomposes complex user queries into focused sub-questions and
determines the optimal retrieval strategy (vector, web, or hybrid).

The planner uses structured output from the LLM to produce a
consistent planning format that downstream agents can consume.
"""

from __future__ import annotations

import json
from litellm import completion
from core.state import AgentState
from config.settings import settings

PLANNER_SYSTEM_PROMPT = """You are a research planning agent. Your job is to analyze a user's question and:

1. Decompose it into 1-4 focused sub-questions that, when answered together, fully address the original query.
2. Determine the best retrieval strategy:
   - "vector": Question is about a specific domain where we have indexed documents
   - "web": Question requires real-time or recent information
   - "hybrid": Question benefits from both document retrieval and web search

Respond in JSON format:
{
    "sub_queries": ["sub-question 1", "sub-question 2", ...],
    "retrieval_strategy": "vector" | "web" | "hybrid",
    "reasoning": "Brief explanation of your decomposition strategy"
}

Keep sub-questions specific, focused, and non-overlapping. Each should be answerable independently."""


def plan(state: AgentState) -> dict:
    """
    Planner agent node for LangGraph.

    Takes the user query and chat history, produces sub-queries
    and a retrieval strategy.

    Args:
        state: Current pipeline state

    Returns:
        Dict with keys to merge into state: sub_queries, retrieval_strategy
    """
    messages = [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
    ]

    # Include chat history for context
    if state.get("chat_history"):
        for turn in state["chat_history"][-5:]:  # Last 5 turns
            messages.append(turn)

    messages.append({
        "role": "user",
        "content": f"Plan the research approach for this query:\n\n{state['query']}"
    })

    response = completion(
        model=settings.default_llm,
        messages=messages,
        temperature=0.1,
        response_format={"type": "json_object"},
    )

    result = json.loads(response.choices[0].message.content)

    return {
        "sub_queries": result.get("sub_queries", [state["query"]]),
        "retrieval_strategy": result.get("retrieval_strategy", "hybrid"),
    }
