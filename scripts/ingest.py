"""
AgentForge — Document Ingestion Script

Ingests documents into Qdrant for the RAG pipeline.
Supports: PDF, Markdown, TXT, HTML files.

Uses LlamaIndex for intelligent chunking with overlap.
"""

from __future__ import annotations

from pathlib import Path
import typer
from rich.console import Console
from rich.progress import Progress

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

from tools.qdrant_store import index_documents, ensure_collection
from config.settings import settings

console = Console()
app = typer.Typer()


@app.command()
def ingest(
    source: str = typer.Argument(..., help="Directory containing documents to ingest"),
    collection: str = typer.Option(None, help="Qdrant collection name"),
    chunk_size: int = typer.Option(512, help="Chunk size in tokens"),
    chunk_overlap: int = typer.Option(50, help="Chunk overlap in tokens"),
):
    """Ingest documents from a directory into Qdrant."""

    collection = collection or settings.qdrant_collection
    source_path = Path(source)

    if not source_path.exists():
        console.print(f"[red]Error: {source} does not exist[/red]")
        raise typer.Exit(1)

    console.print(f"[bold green]AgentForge Document Ingestion[/bold green]")
    console.print(f"Source: {source}")
    console.print(f"Collection: {collection}")
    console.print(f"Chunk size: {chunk_size}, Overlap: {chunk_overlap}")

    # Load documents
    console.print("\n[yellow]Loading documents...[/yellow]")
    reader = SimpleDirectoryReader(input_dir=str(source_path), recursive=True)
    documents = reader.load_data()
    console.print(f"Loaded {len(documents)} documents")

    # Chunk documents
    console.print("[yellow]Chunking documents...[/yellow]")
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes = splitter.get_nodes_from_documents(documents)
    console.print(f"Created {len(nodes)} chunks")

    # Prepare for Qdrant
    docs_to_index = []
    for node in nodes:
        docs_to_index.append({
            "content": node.get_content(),
            "source": node.metadata.get("file_name", "unknown"),
            "metadata": {
                "file_path": node.metadata.get("file_path", ""),
                "page_label": node.metadata.get("page_label", ""),
            },
        })

    # Index into Qdrant
    console.print(f"[yellow]Indexing {len(docs_to_index)} chunks into Qdrant...[/yellow]")
    ensure_collection(collection)
    count = index_documents(docs_to_index, collection=collection)

    console.print(f"\n[bold green]Done! Indexed {count} chunks into '{collection}'[/bold green]")


if __name__ == "__main__":
    app()
