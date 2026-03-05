"""
AgentForge — Web Search via Tavily

Provides real-time web search for queries that need current information.
Tavily is optimized for LLM consumption — returns clean, structured results.
"""

from __future__ import annotations

from tavily import TavilyClient
from core.state import RetrievedDocument
from config.settings import settings


def get_tavily_client() -> TavilyClient:
    """Get Tavily client instance."""
    return TavilyClient(api_key=settings.tavily_api_key)


def search_web(
    query: str,
    max_results: int = 3,
    search_depth: str = "advanced",
    include_raw_content: bool = False,
) -> list[RetrievedDocument]:
    """
    Search the web using Tavily API.

    Args:
        query: Search query
        max_results: Maximum number of results
        search_depth: "basic" or "advanced" (more thorough)
        include_raw_content: Include full page content

    Returns:
        List of RetrievedDocument from web results
    """
    client = get_tavily_client()

    response = client.search(
        query=query,
        max_results=max_results,
        search_depth=search_depth,
        include_raw_content=include_raw_content,
    )

    documents = []
    for result in response.get("results", []):
        doc = RetrievedDocument(
            content=result.get("content", ""),
            source=result.get("url", "web"),
            score=result.get("score", 0.5),
            metadata={
                "title": result.get("title", ""),
                "source_type": "web",
            },
        )
        documents.append(doc)

    return documents
