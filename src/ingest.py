"""Guided Build 1: Campus Knowledge Base Ingestion & Vector Indexing.

Reads Markdown and JSON campus documents from ``data/``, attaches structured
source metadata, splits documents into overlapping chunks, and persists their
embeddings into a local ChromaDB vector store.

Run from the project root:
    python -m src.ingest
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    get_chroma_persist_directory,
    get_embeddings,
)

# Runtime-generated files (like user reminders) live in data/ but should not be
# indexed as static campus knowledge base reference documents.
IGNORED_DATA_FILES = {"reminders.json"}


def _infer_category(filename: str) -> str:
    """Map a data filename to a human-readable category tag for metadata filtering."""
    lower = filename.lower()
    if "faq" in lower:
        return "faq"
    if "event" in lower:
        return "event"
    if "note" in lower or "club" in lower:
        return "notes"
    return "general"


def _load_markdown_file(file_path: Path) -> list[Document]:
    """Load a Markdown file into a single LangChain Document with source metadata."""
    content = file_path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    return [
        Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "category": _infer_category(file_path.name),
            },
        )
    ]


def _format_event_record(event: dict) -> str:
    """Convert a structured event JSON object into readable text for semantic search."""
    tags = ", ".join(event.get("tags", []))
    registration = "Required" if event.get("registration_required") else "Open / Not Required"
    lines = [
        f"Event Title: {event.get('title', 'Untitled Event')}",
        f"Event ID: {event.get('id', 'N/A')}",
        f"Category: {event.get('category', 'event')}",
        f"Date: {event.get('date', 'TBD')}",
        f"Time: {event.get('time', 'TBD')}",
        f"Venue: {event.get('venue', 'TBD')}",
        f"Organizer: {event.get('organizer', 'Campus Club')}",
        f"Registration: {registration}",
        f"Tags: {tags}",
        f"Description: {event.get('description', '')}",
    ]
    return "\n".join(lines)


def _load_json_file(file_path: Path) -> list[Document]:
    """Load a JSON file (list of records or single object) into LangChain Documents."""
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    records = raw if isinstance(raw, list) else [raw]
    category = _infer_category(file_path.name)

    documents: list[Document] = []
    for record in records:
        if isinstance(record, dict):
            # Format event notices cleanly so semantic retrieval captures titles, dates, and venues.
            page_content = (
                _format_event_record(record)
                if "title" in record and "date" in record
                else json.dumps(record, indent=2)
            )
            metadata = {
                "source": file_path.name,
                "category": category,
            }
            if "id" in record:
                metadata["event_id"] = str(record["id"])
            if "date" in record:
                metadata["event_date"] = str(record["date"])
        else:
            page_content = str(record)
            metadata = {"source": file_path.name, "category": category}

        documents.append(Document(page_content=page_content, metadata=metadata))
    return documents


def load_campus_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    """Read all supported Markdown and JSON files from ``data_dir``."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    documents: list[Document] = []
    for file_path in sorted(data_dir.iterdir()):
        if not file_path.is_file() or file_path.name in IGNORED_DATA_FILES:
            continue
        suffix = file_path.suffix.lower()
        if suffix == ".md":
            documents.extend(_load_markdown_file(file_path))
        elif suffix == ".json":
            documents.extend(_load_json_file(file_path))

    return documents


def split_documents(
    documents: Iterable[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into overlapping chunks and assign deterministic ``chunk_id`` metadata.

    Overlap ensures sentences or bullet rules that straddle a split boundary
    remain intact in at least one chunk for reliable retrieval.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(list(documents))

    # Assign per-source sequential chunk IDs so citations remain traceable and human-readable.
    per_source_counts: dict[str, int] = {}
    for chunk in chunks:
        source = str(chunk.metadata.get("source", "unknown"))
        per_source_counts[source] = per_source_counts.get(source, 0) + 1
        chunk.metadata["chunk_id"] = f"{source}#chunk-{per_source_counts[source]}"

    return chunks


def build_vector_store(
    data_dir: Path = DATA_DIR,
    reset_existing: bool = True,
) -> dict:
    """Load, chunk, embed, and persist campus documents into ChromaDB.

    Returns a summary dictionary with document count, chunk count, and sample metadata
    for CLI logging and UI re-index feedback.
    """
    documents = load_campus_documents(data_dir=data_dir)
    if not documents:
        raise ValueError(f"No Markdown or JSON documents found in {data_dir}.")

    chunks = split_documents(documents)
    persist_dir = get_chroma_persist_directory()
    embeddings = get_embeddings()

    if reset_existing and Path(persist_dir).exists():
        # Clear any existing vectors inside the collection instead of deleting files on disk,
        # which avoids SQLite file-lock errors when re-indexing inside a running Streamlit app.
        existing_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
        existing_ids = existing_store.get().get("ids", [])
        if existing_ids:
            existing_store.delete(ids=existing_ids)
        del existing_store

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=persist_dir,
    )

    sample_metadata = chunks[0].metadata if chunks else {}
    return {
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
        "collection_name": COLLECTION_NAME,
        "persist_directory": persist_dir,
        "sample_metadata": sample_metadata,
    }


def main() -> None:
    """CLI entrypoint for Guided Build 1 (`python -m src.ingest`)."""
    print("[Guided Build 1] Starting campus knowledge base ingestion...")
    summary = build_vector_store()
    print(f"  - Documents loaded : {summary['documents_loaded']}")
    print(f"  - Total chunks     : {summary['chunks_created']}")
    print(f"  - Collection       : {summary['collection_name']}")
    print(f"  - Chroma directory : {summary['persist_directory']}")
    print(f"  - Sample metadata  : {summary['sample_metadata']}")
    print("[Guided Build 1] Ingestion complete.")


if __name__ == "__main__":
    main()
