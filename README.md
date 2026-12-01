# Campus AI Assistant (LangChain Workshop: Zero-to-Hero)

A modular, workshop-ready **Campus AI Assistant** built with **LangChain** (`langchain`, `langchain-classic`, `langchain-google-genai`, `langchain-chroma`, `chromadb`, `pydantic`, `streamlit`). It progresses step-by-step across three Guided Builds:

1. **Guided Build 1 (`src/ingest.py`)** — Load Markdown & JSON campus documents from `data/`, attach source metadata (`source`, `category`, `chunk_id`), chunk with overlap (`400` chars / `60` overlap), and persist embeddings in local ChromaDB.
2. **Guided Build 2 (`src/rag_chain.py`)** — Retrieve top-4 chunks, wrap them in `<context>...</context>` XML delimiters for prompt-injection defense, and generate strictly grounded answers with inline source citations.
3. **Guided Build 3 (`src/tools.py`, `src/agent.py`)** — Upgrade to a LangChain tool-calling agent (`create_tool_calling_agent` + `AgentExecutor`) with Pydantic-validated tools (`search_notes`, `list_events`, `set_reminder`) and a `max_iterations=5` loop guardrail.

---

## Project Structure

```text
campus-ai-agent/
├── .gitignore
├── requirements.txt
├── .env.example
├── data/
│   ├── campus_faqs.md          # Library hours, Wi-Fi, exam rules, hostel & mess timings
│   ├── event_notices.json      # Structured upcoming campus events & hackathons
│   └── club_notes.md           # GDG / tech club notes & hackathon guidelines
├── src/
│   ├── __init__.py
│   ├── config.py               # Environment loading, model factories, constants & safety caps
│   ├── ingest.py               # Guided Build 1: Chunking & ChromaDB indexing CLI
│   ├── rag_chain.py            # Guided Build 2: Naive RAG + grounded citations
│   ├── tools.py                # Guided Build 3: Validated @tool definitions
│   └── agent.py                # Guided Build 3: Tool-calling AgentExecutor + XML sandboxing
├── app.py                      # Streamlit Chat UI (Mode toggle, Sources, Tool Trace, Reminders)
└── README.md
```

---

## Setup Instructions

### 1. Create a Python Environment & Install Dependencies
Python **3.11 or 3.12** is recommended.

```bash
cd campus-ai-agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Your Gemini API Key
Copy `.env.example` to `.env` and add your key from Google AI Studio:

```bash
cp .env.example .env
```

Edit `.env`:
```env
GOOGLE_API_KEY=your_actual_gemini_api_key
```

---

## Running the Guided Builds

### Guided Build 1 — Index the Campus Knowledge Base
```bash
python -m src.ingest
```
This reads `data/campus_faqs.md`, `data/club_notes.md`, and `data/event_notices.json`, splits them into 400-character chunks with 60-character overlap, and persists vectors into `./chroma_db`.

### Guided Build 2 — Test Naive RAG from the Terminal (Optional)
```bash
python -m src.rag_chain
```

### Guided Build 3 — Test the Tool-Using Agent from the Terminal (Optional)
```bash
python -m src.agent
```

### Launch the Streamlit Chat Panel
```bash
streamlit run app.py
```

---

## Workshop Test Prompts

Try switching between **Mode 1: Naive RAG Only** and **Mode 2: Full Tool-Using Agent** in the sidebar:

1. **Grounded FAQ Query (Mode 1 or 2):**
   > *"What are the Central Library hours during exam weeks, and what items are prohibited in exams?"*
2. **Missing Knowledge Guardrail (Mode 1 or 2):**
   > *"What is the campus swimming pool schedule?"*
   *(Expected: `"I couldn't find that in the campus knowledge base."`)*
3. **Structured Event Filtering (Mode 2):**
   > *"List all upcoming GDG or AI events in December 2026."*
4. **Action Tool + Validation (Mode 2):**
   > *"Set a reminder for the GDG LangChain Workshop on 2026-12-05 at 09:30."*
   *(Check the sidebar **Saved Reminders** viewer and `data/reminders.json`!)*
