"""
AgentForge — Generator Agent

Synthesizes retrieved context into a coherent, source-attributed response.
Uses LiteLLM for model routing (Claude / GPT-4o / LLaMA-3).

Key features:
- Source attribution: Every claim links back to a retrieved document
- Confidence scoring: Model self-assesses answer completeness
- Structured output for downstream verification
"""

from __future__ import annotations

import json
from litellm import completion
from core.state import AgentState, RetrievedDocument
from config.settings import settings


GENERATOR_SYSTEM_PROMPT = """You are a research synthesis agent. Given retrieved context documents, generate a comprehensive answer to the user's question.

RULES:
1. Only use information from the provided context documents
2. Cite sources using [Source N] notation for every factual claim
3. If the context doesn't contain enough information, say so explicitly
4. Do NOT fabricate information not present in the sources

After your answer, provide a JSON block with:
{
    "confidence": 0.0-1.0,  // How well the sources answer the question
    "sources_used": [1, 2, ...],  // Which source numbers you cited
    "gaps": ["any information gaps you identified"]
}

Wrap the JSON in ```json ... ``` tags."""


def _format_context(documents: list[RetrievedDocument]) -> str:
    """Format retrieved documents into numbered context for the LLM."""
    if not documents:
        return "No documents were retrieved."

    parts = []
    for i, doc in enumerate(documents, 1):
        source_label = doc.source or f"Document {i}"
        parts.append(f"[Source {i}] ({source_label})\n{doc.content}\n")

    return "\n---\n".join(parts)


def _parse_generator_output(text: str) -> tuple[str, float, list[dict]]:
    """
    Parse the generator's response into answer text, confidence, and sources.

    Returns:
        (answer_text, confidence_score, source_list)
    """
    # Split response from JSON metadata
    answer = text
    confidence = 0.5
    sources = []

    if "```json" in text:
        parts = text.split("```json")
        answer = parts[0].strip()
        try:
            json_str = parts[1].split("```")[0].strip()
            meta = json.loads(json_str)
            confidence = meta.get("confidence", 0.5)
            sources = [{"index": s} for s in meta.get("sources_used", [])]
        except (json.JSONDecodeError, IndexError):
            pass

    return answer, confidence, sources


def generate(state: AgentState) -> dict:
    """
    Generator agent node for LangGraph.

    Takes retrieved documents and synthesizes a response with
    source attribution and confidence scoring.

    Args:
        state: Current pipeline state (needs query, retrieved_documents)

    Returns:
        Dict with response, confidence, sources
    """
    context = _format_context(state.get("retrieved_documents", []))

    messages = [
        {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
    ]

    # Include recent chat history for conversational context
    if state.get("chat_history"):
        for turn in state["chat_history"][-3:]:
            messages.append(turn)

    user_prompt = f"""Question: {state['query']}

Retrieved Context:
{context}

Generate a comprehensive, source-attributed answer."""

    messages.append({"role": "user", "content": user_prompt})

    response = completion(
        model=settings.default_llm,
        messages=messages,
        temperature=settings.temperature,
        max_tokens=2048,
    )

    raw_output = response.choices[0].message.content
    answer, confidence, sources = _parse_generator_output(raw_output)

    # Enrich sources with actual document metadata
    docs = state.get("retrieved_documents", [])
    for src in sources:
        idx = src.get("index", 0) - 1  # Convert 1-indexed to 0-indexed
        if 0 <= idx < len(docs):
            src["source"] = docs[idx].source
            src["score"] = docs[idx].score

    return {
        "response": answer,
        "confidence": confidence,
        "sources": sources,
    }
