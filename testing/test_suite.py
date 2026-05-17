import pytest
import os
from dotenv import load_dotenv

load_dotenv()

# ── API Connection ─────────────────────────────────────────────────────────────

def test_anthropic_api_key_exists():
    """Check that the API key is present in the environment."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    assert api_key is not None, "ANTHROPIC_API_KEY is not set in .env"
    assert len(api_key) > 0, "ANTHROPIC_API_KEY is empty"

def test_anthropic_api_connection():
    """Test that we can make a real API call to Anthropic."""
    import anthropic
    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=50,
        messages=[{"role": "user", "content": "Reply with the word CONNECTED and nothing else."}]
    )
    assert response.content[0].text.strip() == "CONNECTED"

# ── Ingest & Vector DB ─────────────────────────────────────────────────────────

def test_docs_folder_exists():
    """Check that the docs folder exists and contains at least one PDF."""
    docs_path = "dataProcessing/docs"
    assert os.path.exists(docs_path), "dataProcessing/docs folder not found"
    pdfs = [f for f in os.listdir(docs_path) if f.endswith(".pdf")]
    assert len(pdfs) > 0, "No PDF files found in dataProcessing/docs"

def test_vector_db_exists():
    """Check that the vector database has been built."""
    db_path = "dataProcessing/db"
    assert os.path.exists(db_path), "Vector DB not found — run dataProcessing/ingest.py first"

def test_vector_db_retrieval():
    """Test that the vector DB returns results for a basic query."""
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory="dataProcessing/db", embedding_function=embeddings)

    results = vectordb.similarity_search("what is this document about?", k=3)
    assert len(results) > 0, "Vector DB returned no results"
    assert len(results[0].page_content) > 0, "Retrieved chunk is empty"

# ── Agents ─────────────────────────────────────────────────────────────────────

def test_planner_agent_returns_list():
    """Test that the planner returns a non-empty list of sub-questions."""
    from agents.planner import planner_agent
    result = planner_agent("What is this document about?")
    assert isinstance(result, list), "Planner should return a list"
    assert len(result) > 0, "Planner returned an empty list"
    assert all(isinstance(q, str) for q in result), "All sub-questions should be strings"

def test_retriever_agent_returns_dict():
    """Test that the retriever returns a dict with results for each question."""
    from agents.retriever import retriever_agent
    questions = ["What is the main topic?", "Who are the authors?"]
    result = retriever_agent(questions)
    assert isinstance(result, dict), "Retriever should return a dict"
    assert len(result) == len(questions), "Retriever should return results for each question"

def test_summarizer_agent_returns_string():
    """Test that the summarizer returns a non-empty string."""
    from agents.summarizer import summarizer_agent
    test_context = {
        "What is this about?": ["This is a test document about driver behavior analysis."]
    }
    result = summarizer_agent("What is this about?", test_context)
    assert isinstance(result, str), "Summarizer should return a string"
    assert len(result) > 0, "Summarizer returned an empty string"