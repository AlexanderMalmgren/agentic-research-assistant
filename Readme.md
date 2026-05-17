# Multi-Agent Research Assistant

A locally-grounded, multi-agent RAG (Retrieval Augmented Generation) system built with Python and the Anthropic API. The system uses three specialized agents working in sequence to answer questions grounded in local documents — no internet access required.

---

## Overview

This project was built as a practical introduction to agentic AI systems. It demonstrates core concepts used in production agentic pipelines:

- **Multi-agent orchestration** — specialized agents with distinct roles
- **RAG (Retrieval Augmented Generation)** — grounding answers in local documents
- **Local vector storage** — all document data stays on your machine
- **Honest uncertainty** — agents explicitly state when context is insufficient rather than hallucinating

---

## Architecture

```
[Planner Agent]     →   Breaks the user's question into focused sub-questions
        ↓
[Retriever Agent]   →   Searches local vector DB for relevant document chunks
        ↓
[Summarizer Agent]  →   Synthesizes retrieved chunks into a coherent answer
```

---

## Project Structure

```
agentic/
├── agents/
│   ├── __init__.py
│   ├── planner.py        # Breaks questions into sub-questions
│   ├── retriever.py      # Searches local vector database
│   └── summarizer.py     # Synthesizes chunks into final answer
├── dataProcessing/
│   ├── __init__.py
│   ├── docs/             # Place your PDF documents here
│   ├── db/               # Auto-generated local vector database (gitignored)
│   └── ingest.py         # Loads PDFs and builds the vector database
├── .env                  # API key (gitignored, never committed)
├── .gitignore
├── requirements.txt
└── main.py               # Entry point — interactive CLI
```

---

## Prerequisites

- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com)

---

## Setup

**1. Clone the repository**
```bash
git clone <your-repo-url>
cd agentic
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Set up your API key**

Create a `.env` file in the project root:
```
ANTHROPIC_API_KEY=your-key-here
```

**5. Add your documents**

Place any PDF files you want to query into `dataProcessing/docs/`.

**6. Build the vector database**
```bash
python dataProcessing/ingest.py
```

**7. Run the assistant**
```bash
python main.py
```

---

## Usage

Once running, type any question about your documents and the three agents will work together to find and synthesize an answer:

```
==================================================
  Multi-Agent Research Assistant
==================================================
Type your question below. Type 'quit' to exit.

Question: What is the main topic of this document?
```

Type `quit` to exit.

---

## Tech Stack

| Component | Library |
|---|---|
| LLM | Anthropic API (claude-sonnet-4-6) |
| Document loading | LangChain + pypdf |
| Text splitting | langchain-text-splitters |
| Embeddings | HuggingFace (all-MiniLM-L6-v2, runs locally) |
| Vector database | ChromaDB (runs locally) |
| Environment variables | python-dotenv |

---

## Key Design Decisions

**Why local embeddings?**
The `all-MiniLM-L6-v2` embedding model runs entirely on your machine. Document content never leaves your environment except for the final API call to Claude for summarization.

**Why no web search?**
The system is intentionally closed — it only answers from your provided documents. This makes it suitable for sensitive or proprietary documentation.

**Why three separate agents?**
Separation of concerns makes each agent easier to test, tune, and replace independently. The planner, retriever, and summarizer can each be improved without touching the others.

---

## Notes

- Always run scripts from the **project root**, not from inside subfolders
- Delete and rebuild `dataProcessing/db/` if you add or change documents
- The `.env` file and `dataProcessing/db/` are gitignored and will never be committed