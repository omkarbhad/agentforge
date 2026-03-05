"""
AgentForge — Interactive Demo

CLI-based research assistant that runs queries through
the full multi-agent pipeline with real-time status updates.
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from core.pipeline import run_query

console = Console()
app = typer.Typer()


@app.command()
def demo(
    user_id: str = typer.Option("demo_user", help="User ID for memory"),
    no_memory: bool = typer.Option(False, help="Disable mem0 memory"),
):
    """Interactive AgentForge research assistant."""

    console.print(Panel.fit(
        "[bold green]AgentForge[/bold green] — Multi-Agent Research System\n"
        "Type your research question. Type 'quit' to exit.",
        border_style="green",
    ))

    chat_history: list[dict] = []

    while True:
        console.print()
        query = console.input("[bold cyan]You:[/bold cyan] ")

        if query.lower() in ("quit", "exit", "q"):
            console.print("[yellow]Goodbye![/yellow]")
            break

        if not query.strip():
            continue

        console.print("[dim]Processing through Planner → Retriever → Generator → Verifier...[/dim]")

        result = run_query(
            query=query,
            user_id=user_id,
            chat_history=chat_history,
            use_memory=not no_memory,
        )

        # Display response
        console.print()
        console.print(Panel(
            Markdown(result["response"]),
            title="[bold green]AgentForge Response[/bold green]",
            border_style="green",
        ))

        # Display metadata
        verified_str = "[green]✓ Verified[/green]" if result["is_verified"] else "[red]✗ Unverified[/red]"
        confidence_str = f"{result['confidence']:.0%}"
        retries = result["retry_count"]

        console.print(
            f"  {verified_str}  |  "
            f"Confidence: [cyan]{confidence_str}[/cyan]  |  "
            f"Retries: {retries}  |  "
            f"Sources: {len(result.get('sources', []))}"
        )

        if result.get("verification"):
            v = result["verification"]
            console.print(
                f"  Faithfulness: [cyan]{v['faithfulness_score']:.2f}[/cyan]  |  "
                f"Claims: {v['supported_claims']}/{v['total_claims']} supported"
            )

        # Update chat history
        chat_history.append({"role": "user", "content": query})
        chat_history.append({"role": "assistant", "content": result["response"]})


if __name__ == "__main__":
    app()
