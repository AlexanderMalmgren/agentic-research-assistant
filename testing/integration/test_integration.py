import pytest
import os
from dotenv import load_dotenv

load_dotenv()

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

def test_full_pipeline():
    """Test the full agent pipeline end to end."""
    from agents.planner import planner_agent
    from agents.retriever import retriever_agent
    from agents.summarizer import summarizer_agent

    question = "What is this document about?"
    sub_questions = planner_agent(question)
    assert len(sub_questions) > 0

    context = retriever_agent(sub_questions)
    assert len(context) > 0

    answer = summarizer_agent(question, context)
    assert len(answer) > 0

# pytest testing/integration/ -v -k "test_anthropic_api_connection"