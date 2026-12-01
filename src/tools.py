"""Guided Build 3: Validated LangChain Tools for the Campus AI Agent.

Defines three ``@tool`` functions backed by strict Pydantic ``args_schema``
models so invalid inputs are caught before executing vector searches, file
reads, or reminder writes.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from src.config import (
    COLLECTION_NAME,
    EVENTS_FILE,
    REMINDERS_FILE,
    TOP_K,
    get_chroma_persist_directory,
    get_embeddings,
)

# Accepted timestamp formats for reminder validation.
ACCEPTED_DATETIME_FORMATS = (
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d",
)


class SearchNotesInput(BaseModel):
    """Input schema for semantic search over campus FAQs and club notes."""

    query: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="Natural-language search query about campus FAQs, rules, or club notes.",
    )

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Search query must contain at least 2 non-whitespace characters.")
        return cleaned


class ListEventsInput(BaseModel):
    """Input schema for filtering structured campus event notices."""

    category_or_date: str = Field(
        default="all",
        max_length=100,
        description=(
            "Filter string such as 'all', a category ('workshop', 'hackathon', 'club_meetup'), "
            "a tag ('gdg', 'ai'), a keyword, or a date prefix ('2026-12-05', '2026-12')."
        ),
    )

    @field_validator("category_or_date")
    @classmethod
    def normalize_filter(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned or "all"


class SetReminderInput(BaseModel):
    """Input schema for saving a campus reminder with validated timestamp."""

    title: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Short descriptive title for the reminder (e.g., 'GDG LangChain Workshop').",
    )
    datetime_str: str = Field(
        ...,
        description="Reminder date and time in 'YYYY-MM-DD HH:MM' or ISO 'YYYY-MM-DDTHH:MM' format.",
    )

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Reminder title cannot be empty.")
        return cleaned

    @field_validator("datetime_str")
    @classmethod
    def validate_datetime_format(cls, value: str) -> str:
        cleaned = value.strip()
        for fmt in ACCEPTED_DATETIME_FORMATS:
            try:
                parsed = datetime.strptime(cleaned, fmt)
                # Normalize to a consistent readable timestamp format.
                return parsed.strftime("%Y-%m-%d %H:%M")
            except ValueError:
                continue
        raise ValueError(
            "Invalid datetime format. Please use 'YYYY-MM-DD HH:MM' "
            "(for example, '2026-12-05 09:30') or 'YYYY-MM-DD'."
        )


def load_reminders(reminders_file: Path = REMINDERS_FILE) -> list[dict]:
    """Read saved reminders from disk, returning an empty list if none exist yet."""
    if not reminders_file.exists():
        return []
    try:
        data = json.loads(reminders_file.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


@tool(args_schema=SearchNotesInput)
def search_notes(query: str) -> str:
    """Search campus FAQs, club notes, and indexed notices in ChromaDB."""
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=get_chroma_persist_directory(),
    )
    docs = vector_store.similarity_search(query, k=TOP_K)
    if not docs:
        return "<context>\nNo matching campus notes found in the knowledge base.\n</context>"

    blocks: list[str] = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        chunk_id = doc.metadata.get("chunk_id", "unknown-chunk")
        blocks.append(f"[Source: {source} | {chunk_id}]\n{doc.page_content.strip()}")

    # Wrap retrieved excerpts in <context> tags so the agent treats them strictly as reference data.
    joined = "\n\n---\n\n".join(blocks)
    return f"<context>\n{joined}\n</context>"


@tool(args_schema=ListEventsInput)
def list_events(category_or_date: str = "all") -> str:
    """List upcoming campus events from event_notices.json filtered by date, category, tag, or keyword."""
    if not EVENTS_FILE.exists():
        return "Event notices file not found at data/event_notices.json."

    events = json.loads(EVENTS_FILE.read_text(encoding="utf-8"))
    if not isinstance(events, list):
        return "Event notices data is malformed."

    needle = category_or_date.strip().lower()
    if needle == "all":
        matched = events
    else:
        matched = []
        for event in events:
            searchable_fields = [
                str(event.get("category", "")),
                str(event.get("date", "")),
                str(event.get("title", "")),
                str(event.get("organizer", "")),
                str(event.get("venue", "")),
                str(event.get("description", "")),
                " ".join(str(tag) for tag in event.get("tags", [])),
            ]
            haystack = " ".join(searchable_fields).lower()
            if needle in haystack:
                matched.append(event)

    if not matched:
        return f"[Source: event_notices.json]\nNo upcoming events matched filter: '{category_or_date}'."

    lines = [f"[Source: event_notices.json] Found {len(matched)} matching event(s):"]
    for evt in matched:
        tags = ", ".join(evt.get("tags", []))
        lines.append(
            f"- {evt.get('title')} ({evt.get('category')}) | "
            f"Date: {evt.get('date')} | Time: {evt.get('time')} | "
            f"Venue: {evt.get('venue')} | Organizer: {evt.get('organizer')} | "
            f"Tags: [{tags}]\n  Details: {evt.get('description')}"
        )
    return "\n".join(lines)


@tool(args_schema=SetReminderInput)
def set_reminder(title: str, datetime_str: str) -> str:
    """Save a validated student reminder to data/reminders.json and return a confirmation receipt."""
    REMINDERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    reminders = load_reminders(REMINDERS_FILE)

    reminder_record = {
        "id": f"rem-{uuid.uuid4().hex[:8]}",
        "title": title,
        "datetime": datetime_str,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    reminders.append(reminder_record)
    REMINDERS_FILE.write_text(json.dumps(reminders, indent=2), encoding="utf-8")

    return (
        f"Reminder saved successfully!\n"
        f"- Receipt ID: {reminder_record['id']}\n"
        f"- Title: {reminder_record['title']}\n"
        f"- Scheduled For: {reminder_record['datetime']}\n"
        f"- Stored In: data/reminders.json"
    )


CAMPUS_TOOLS = [search_notes, list_events, set_reminder]
