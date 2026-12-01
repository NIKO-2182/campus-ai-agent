"""Centralized configuration, model factories, and safety constants.

Keeping hyperparameters, model identifiers, and safety caps in one module
makes it easy to tune chunking or swap models across Guided Builds 1–3
without hunting through individual files.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Project root resolved relative to this file so CLI and Streamlit invocations
# locate data/ and chroma_db/ reliably regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env at project root (if present).
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# --- Model Configuration ---
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-flash-lite-latest"
# Low temperature reduces creative drift so the assistant sticks to retrieved facts.
LLM_TEMPERATURE = 0.1

# --- Vector Store & Chunking Configuration ---
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "campus_knowledge_base"
# 400 characters keeps chunks focused on a single FAQ bullet or rule;
# 60 characters (15% overlap) preserves context across chunk boundaries so
# sentences or rules split at a boundary still remain searchable.
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

# --- Retrieval & Safety Guardrails ---
TOP_K = 4
# Hard cap on agent reasoning/tool steps to prevent runaway tool-calling loops.
MAX_AGENT_STEPS = 5

# --- Data Paths ---
DATA_DIR = PROJECT_ROOT / "data"
EVENTS_FILE = DATA_DIR / "event_notices.json"
REMINDERS_FILE = DATA_DIR / "reminders.json"


def get_chroma_persist_directory() -> str:
    """Return the resolved path string for ChromaDB persistence."""
    persist_path = Path(CHROMA_PERSIST_DIR)
    if not persist_path.is_absolute():
        persist_path = PROJECT_ROOT / persist_path
    return str(persist_path)


def validate_api_key() -> str:
    """Verify that GOOGLE_API_KEY is configured and not the template placeholder."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_google_api_key_here":
        raise EnvironmentError(
            "GOOGLE_API_KEY is missing or still set to the placeholder value. "
            "Copy .env.example to .env and add a valid Gemini API key."
        )
    return api_key


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create the Gemini embedding model used by both ingestion and retrieval.

    Using the exact same embedding model at index time and query time is
    essential so vectors live in the same semantic space.
    """
    api_key = validate_api_key()
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )


def get_llm(temperature: float = LLM_TEMPERATURE) -> ChatGoogleGenerativeAI:
    """Create the Gemini chat model configured for grounded campus Q&A and tool calling."""
    api_key = validate_api_key()
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=temperature,
        google_api_key=api_key,
    )
