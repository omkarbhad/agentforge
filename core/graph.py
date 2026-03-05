"""
AgentForge — LangGraph Pipeline Construction

Builds the stateful agent graph with conditional edges:

    START → Planner → Retriever → Generator → Verifier
                ↑                                  │
                └──── retry (if not verified) ──────┘
                                                   │
                                              → RESPOND

The verification loop is the key to reducing hallucinations.
Max 2 retries before returning best-effort response.
"""

from langgraph.graph import StateGraph, END

from core.state import AgentState
from agents.planner import plan
from agents.retriever import retrieve
from agents.generator import generate
from agents.verifier import verify, should_retry


def build_graph() -> StateGraph:
    """
    Construct the AgentForge pipeline as a LangGraph StateGraph.

    Graph topology:
        plan → retrieve → generate → verify → (retry | respond)

    The conditional edge after verify routes back to retrieve
    if faithfulness is below threshold and retries remain.

    Returns:
        Compiled LangGraph StateGraph ready for invocation
    """
    graph = StateGraph(AgentState)

    # --- Add nodes ---
    graph.add_node("plan", plan)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("verify", verify)

    # --- Add edges ---
    graph.set_entry_point("plan")

    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "verify")

    # Conditional: retry retrieval or return response
    graph.add_conditional_edges(
        "verify",
        should_retry,
        {
            "retrieve": "retrieve",   # Loop back for better context
            "respond": END,            # Done — return final answer
        },
    )

    return graph.compile()


# Singleton compiled graph
pipeline = build_graph()
