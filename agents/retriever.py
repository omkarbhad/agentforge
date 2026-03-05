"""
AgentForge — Retriever Agent

Hybrid retrieval combining Qdrant vector search with Tavily web search.
Uses Reciprocal Rank Fusion (RRF) to merge results from multiple sources
into a unified ranked list.

Retrieval strategy (from Planner):
- "vector": Only Qdrant semantic search
- "web": Only Tavily web search
- "hybrid": Both, merged with RRF
"""

from __future__ import annotations

from core.state import AgentState, RetrievedDocument
from tools.qdrant_store import search_qdrant
from tools.web_search import search_web
from config.settings import settings


def reciprocal_rank_fusion(
    result_lists: list[list[RetrievedDocument]],
    k: int = 60,
) -> list[RetrievedDocument]:
    """
    Reciprocal Rank Fusion (RRF) to merge multiple ranked lists.

    RRF score = sum(1 / (k + rank_i)) for each list where doc appears.
    Higher k reduces the impact of high-ranking outliers.

    Args:
        result_lists: Multiple ranked document lists
        k: RRF constant (default 60, from original paper)

    Returns:
        Merged and re-ranked document list
    """
    scores: dict[str, float] = {}
    doc_map: dict[str, RetrievedDocument] = {}

    for result_list in result_lists:
        for rank, doc in enumerate(result_list):
            doc_key = doc.content[:200]  # Use content prefix as dedup key
            scores[doc_key] = scores.get(doc_key, 0.0) + 1.0 / (k + rank + 1)
            if doc_key not in doc_map:
                doc_map[doc_key] = doc

    # Sort by fused score (descending)
    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    fused_docs = []
    for key in sorted_keys:
        doc = doc_map[key]
        doc.score = scores[key]  # Replace with RRF score
        fused_docs.append(doc)

    return fused_docs


def retrieve(state: AgentState) -> dict:
    """
    Retriever agent node for LangGraph.

    Executes retrieval based on the planner's strategy, using sub-queries
    to fetch relevant documents from Qdrant and/or the web.

    Args:
        state: Current pipeline state (needs sub_queries, retrieval_strategy)

    Returns:
        Dict with retrieved_documents and retrieval_queries_used
    """
    strategy = state.get("retrieval_strategy", "hybrid")
    queries = state.get("sub_queries", [state["query"]])
    all_results: list[list[RetrievedDocument]] = []

    # Vector retrieval from Qdrant
    if strategy in ("vector", "hybrid"):
        for query in queries:
            docs = search_qdrant(
                query=query,
                collection=settings.qdrant_collection,
                top_k=settings.similarity_top_k,
            )
            if docs:
                all_results.append(docs)

    # Web retrieval via Tavily
    if strategy in ("web", "hybrid"):
        for query in queries:
            docs = search_web(query=query, max_results=3)
            if docs:
                all_results.append(docs)

    # Merge with RRF if multiple result lists
    if len(all_results) > 1:
        merged = reciprocal_rank_fusion(all_results)
    elif len(all_results) == 1:
        merged = all_results[0]
    else:
        merged = []

    # Cap total documents
    merged = merged[: settings.max_retrieval_docs]

    return {
        "retrieved_documents": merged,
        "retrieval_queries_used": queries,
    }
