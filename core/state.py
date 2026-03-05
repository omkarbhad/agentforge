"""
AgentForge — LangGraph State Definition

The state flows through the entire agent pipeline. Each agent reads from
and writes to this shared state object. LangGraph handles state transitions
and conditional routing based on state values.
"""

from __future__ import annotations
from typing import TypedDict, Annotated, Sequence
from dataclasses import dataclass, field
import operator


@dataclass
class RetrievedDocument:
    """A single retrieved document with metadata."""
    content: str
    source: str
    score: float
    metadata: dict = field(default_factory=dict)


@dataclass
class VerificationResult:
    """Result of fact-checking a generated response."""
    faithfulness_score: float
    claims: list[str]
    supported_claims: list[str]
    unsupported_claims: list[str]
    reasoning: str


class AgentState(TypedDict):
    """
    Shared state for the LangGraph pipeline.

    Each key is updated by specific agents:
    - Planner: sub_queries, retrieval_strategy
    - Retriever: retrieved_documents
    - Generator: response, sources, confidence
    - Verifier: verification, is_verified
    """

    # --- Input ---
    query: str                                          # Original user query
    chat_history: list[dict]                            # Previous conversation turns

    # --- Planner Output ---
    sub_queries: list[str]                              # Decomposed sub-questions
    retrieval_strategy: str                             # "vector" | "web" | "hybrid"

    # --- Retriever Output ---
    retrieved_documents: list[RetrievedDocument]         # Retrieved context
    retrieval_queries_used: list[str]                    # Actual queries sent to retriever

    # --- Generator Output ---
    response: str                                        # Generated answer
    sources: list[dict]                                  # Source attributions
    confidence: float                                    # Model confidence score

    # --- Verifier Output ---
    verification: VerificationResult | None              # Fact-check results
    is_verified: bool                                    # Passed verification?

    # --- Pipeline Metadata ---
    retry_count: int                                     # Verification retry counter
    error: str | None                                    # Error message if any
    trace_id: str | None                                 # LangSmith trace ID


def create_initial_state(query: str, chat_history: list[dict] | None = None) -> AgentState:
    """Create a fresh pipeline state from a user query."""
    return AgentState(
        query=query,
        chat_history=chat_history or [],
        sub_queries=[],
        retrieval_strategy="hybrid",
        retrieved_documents=[],
        retrieval_queries_used=[],
        response="",
        sources=[],
        confidence=0.0,
        verification=None,
        is_verified=False,
        retry_count=0,
        error=None,
        trace_id=None,
    )
