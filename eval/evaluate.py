"""
AgentForge — Ragas Evaluation Pipeline

Evaluates the multi-agent pipeline on standard RAG metrics:
- Faithfulness: Is the answer grounded in retrieved context?
- Answer Relevancy: Does the answer address the question?
- Context Precision: Are retrieved documents relevant?
- Context Recall: Are all needed facts retrieved?

Also benchmarks against a single-agent baseline to measure
the impact of the verification loop.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from dataclasses import asdict

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from datasets import Dataset
import typer
from rich.console import Console
from rich.table import Table

from core.graph import pipeline
from core.state import create_initial_state

console = Console()
app = typer.Typer()


def run_pipeline_on_dataset(
    dataset_path: str,
) -> tuple[list[dict], list[dict]]:
    """
    Run the AgentForge pipeline on an evaluation dataset.

    Args:
        dataset_path: Path to JSON dataset with questions and ground truth

    Returns:
        (pipeline_results, timing_data)
    """
    with open(dataset_path) as f:
        eval_data = json.load(f)

    results = []
    timings = []

    for item in eval_data:
        query = item["question"]
        ground_truth = item.get("ground_truth", "")

        console.print(f"[cyan]Processing:[/cyan] {query[:80]}...")

        start = time.time()
        state = create_initial_state(query)
        final_state = pipeline.invoke(state)
        elapsed = time.time() - start

        # Collect results in Ragas format
        retrieved_contexts = [
            doc.content for doc in final_state.get("retrieved_documents", [])
        ]

        results.append({
            "question": query,
            "answer": final_state.get("response", ""),
            "contexts": retrieved_contexts,
            "ground_truth": ground_truth,
        })

        timings.append({
            "question": query,
            "latency_s": elapsed,
            "retry_count": final_state.get("retry_count", 0),
            "is_verified": final_state.get("is_verified", False),
            "faithfulness_score": (
                final_state["verification"].faithfulness_score
                if final_state.get("verification")
                else None
            ),
            "num_sources": len(retrieved_contexts),
        })

    return results, timings


def evaluate_with_ragas(results: list[dict]) -> dict:
    """
    Run Ragas evaluation on pipeline results.

    Returns:
        Dict of metric_name: score
    """
    dataset = Dataset.from_list(results)

    scores = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )

    return dict(scores)


@app.command()
def main(
    dataset: str = typer.Argument(..., help="Path to evaluation dataset JSON"),
    output: str = typer.Option("eval/results.json", help="Output results path"),
    baseline: bool = typer.Option(False, help="Also run single-agent baseline"),
):
    """Run AgentForge evaluation pipeline."""

    console.print("[bold green]AgentForge Evaluation[/bold green]")
    console.print(f"Dataset: {dataset}")

    # Run pipeline
    results, timings = run_pipeline_on_dataset(dataset)

    # Ragas evaluation
    console.print("\n[yellow]Running Ragas evaluation...[/yellow]")
    ragas_scores = evaluate_with_ragas(results)

    # Display results
    table = Table(title="AgentForge Evaluation Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", style="green")

    for metric, score in ragas_scores.items():
        table.add_row(metric, f"{score:.4f}")

    # Add timing stats
    avg_latency = sum(t["latency_s"] for t in timings) / len(timings)
    retry_rate = sum(1 for t in timings if t["retry_count"] > 0) / len(timings)
    verify_rate = sum(1 for t in timings if t["is_verified"]) / len(timings)

    table.add_row("---", "---")
    table.add_row("Avg Latency (s)", f"{avg_latency:.2f}")
    table.add_row("Retry Rate", f"{retry_rate:.1%}")
    table.add_row("Verification Pass Rate", f"{verify_rate:.1%}")

    console.print(table)

    # Save results
    output_data = {
        "ragas_scores": ragas_scores,
        "timings": timings,
        "summary": {
            "avg_latency_s": avg_latency,
            "retry_rate": retry_rate,
            "verification_pass_rate": verify_rate,
            "total_questions": len(results),
        },
    }

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(output_data, f, indent=2, default=str)

    console.print(f"\n[green]Results saved to {output}[/green]")


if __name__ == "__main__":
    app()
