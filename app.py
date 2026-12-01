"""Interactive Streamlit Chat Panel for the Campus AI Assistant Workshop.

Supports switching between:
- Mode 1: Naive RAG Only (Guided Build 2)
- Mode 2: Full Tool-Using Agent (Guided Build 3)

Displays assistant answers, expandable Verified Sources drawers, expandable
Agent Tool Trace boxes, a Re-index Campus Data button, and live Saved Reminders.
"""

from __future__ import annotations

import json

import streamlit as st

from src.agent import run_agent
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_AGENT_STEPS, TOP_K
from src.ingest import build_vector_store
from src.rag_chain import query_rag
from src.tools import load_reminders

MODE_RAG = "Mode 1: Naive RAG Only (Guided Build 2)"
MODE_AGENT = "Mode 2: Full Tool-Using Agent (Guided Build 3)"

st.set_page_config(
    page_title="Campus AI Assistant",
    page_icon="🎓",
    layout="wide",
)


def _render_sources_drawer(sources: list[dict]) -> None:
    """Render an expandable drawer showing retrieved chunks and source metadata."""
    with st.expander(f"Verified Sources ({len(sources)})", expanded=False):
        if not sources:
            st.caption("No knowledge-base chunks were retrieved for this response.")
            return

        for idx, src in enumerate(sources, start=1):
            filename = src.get("filename", "unknown")
            chunk_id = src.get("chunk_id", f"chunk-{idx}")
            category = src.get("category") or src.get("tool", "reference")
            st.markdown(f"**{idx}. `{filename}`** — `{chunk_id}` *(tag: {category})*")
            st.code(src.get("snippet", ""), language="markdown")


def _render_tool_trace_box(tool_calls: list[dict]) -> None:
    """Render an expandable trace showing invoked agent tools, JSON arguments, and outputs."""
    with st.expander(f"Agent Tool Trace ({len(tool_calls)})", expanded=False):
        if not tool_calls:
            st.caption("No tools were called for this response.")
            return

        for call in tool_calls:
            step = call.get("step", "?")
            tool_name = call.get("tool", "unknown")
            tool_input = call.get("tool_input", {})
            output = call.get("output", "")

            st.markdown(f"**Step {step}: `{tool_name}`**")
            st.markdown("Arguments (JSON):")
            st.code(json.dumps(tool_input, indent=2, default=str), language="json")
            st.markdown("Tool Output:")
            st.code(output, language="text")


def _render_sidebar() -> str:
    """Render workshop controls, indexing action, and live Saved Reminders viewer."""
    with st.sidebar:
        st.title("🎓 Campus AI Controls")
        selected_mode = st.radio(
            "Pipeline Mode",
            options=[MODE_RAG, MODE_AGENT],
            index=1,
            help=(
                "Mode 1 tests pure Naive RAG retrieval with citations. "
                "Mode 2 enables the LangChain agent with search_notes, list_events, and set_reminder."
            ),
        )

        st.divider()
        st.subheader("Knowledge Base (Guided Build 1)")
        st.caption(
            f"Chunk size: `{CHUNK_SIZE}` | Overlap: `{CHUNK_OVERLAP}` | "
            f"Top-K: `{TOP_K}` | Max agent steps: `{MAX_AGENT_STEPS}`"
        )

        if st.button("Re-index Campus Data", use_container_width=True, type="primary"):
            with st.spinner("Chunking, embedding, and indexing data/ into ChromaDB..."):
                try:
                    summary = build_vector_store(reset_existing=True)
                    st.success(
                        f"Indexed {summary['documents_loaded']} docs into "
                        f"{summary['chunks_created']} chunks."
                    )
                except Exception as exc:
                    st.error(f"Re-indexing failed: {exc}")

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.subheader("Saved Reminders")
        reminders = load_reminders()
        if not reminders:
            st.caption("No reminders saved yet. Ask the Agent in Mode 2 to set one!")
        else:
            for rem in reversed(reminders):
                st.markdown(
                    f"- **{rem.get('title', 'Reminder')}**  \n"
                    f"  🕒 `{rem.get('datetime', '')}` · ID: `{rem.get('id', '')}`"
                )

    return selected_mode


def main() -> None:
    """Main Streamlit chat application."""
    selected_mode = _render_sidebar()

    st.title("Campus AI Assistant")
    st.caption(
        "Hands-on LangChain Workshop — Naive RAG + Grounded Citations + Tool-Using Agent"
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render previous conversation turns along with their stored drawers.
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if "sources" in msg:
                    _render_sources_drawer(msg["sources"])
                if msg.get("mode") == MODE_AGENT:
                    _render_tool_trace_box(msg.get("tool_calls", []))

    prompt = st.chat_input("Ask about library hours, exam rules, GDG events, or set a reminder...")
    if not prompt:
        return

    # Append and display user message immediately.
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build prior chat history (excluding the just-appended prompt) for Agent mode.
    prior_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                if selected_mode == MODE_RAG:
                    response = query_rag(prompt)
                    answer = response["answer"]
                    sources = response["sources"]
                    tool_calls: list[dict] = []
                else:
                    response = run_agent(prompt, chat_history=prior_history)
                    answer = response["answer"]
                    sources = response["sources"]
                    tool_calls = response["tool_calls"]
            except Exception as exc:
                answer = f"⚠️ Error running assistant: {exc}"
                sources = []
                tool_calls = []

        st.markdown(answer)
        _render_sources_drawer(sources)
        if selected_mode == MODE_AGENT:
            _render_tool_trace_box(tool_calls)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "mode": selected_mode,
            "sources": sources,
            "tool_calls": tool_calls,
        }
    )

    # Refresh sidebar immediately when a reminder tool call succeeded.
    if any(call.get("tool") == "set_reminder" for call in tool_calls):
        st.rerun()


if __name__ == "__main__":
    main()
