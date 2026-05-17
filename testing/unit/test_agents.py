import pytest
from unittest.mock import patch, MagicMock

# ── Planner ────────────────────────────────────────────────────────────────────

@patch("agents.planner.client")
def test_planner_returns_list(mock_client):
    """Planner should parse API response into a list of strings."""
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="1. What is the topic?\n2. Who wrote it?\n3. What are the findings?")]
    )
    from agents.planner import planner_agent
    result = planner_agent("Summarize this document")
    assert isinstance(result, list)
    assert len(result) == 3
    assert all(isinstance(q, str) for q in result)

@patch("agents.planner.client")
def test_planner_handles_empty_response(mock_client):
    """Planner should return empty list if API returns nothing."""
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="")]
    )
    from agents.planner import planner_agent
    result = planner_agent("Summarize this document")
    assert isinstance(result, list)

# ── Retriever ──────────────────────────────────────────────────────────────────

@patch("agents.retriever.vectordb")
def test_retriever_returns_dict(mock_vectordb):
    """Retriever should return a dict keyed by question."""
    mock_vectordb.similarity_search.return_value = [
        MagicMock(page_content="This is a chunk about driver behavior.")
    ]
    from agents.retriever import retriever_agent
    questions = ["What is the topic?", "Who wrote it?"]
    result = retriever_agent(questions)
    assert isinstance(result, dict)
    assert len(result) == 2

@patch("agents.retriever.vectordb")
def test_retriever_handles_no_results(mock_vectordb):
    """Retriever should handle empty search results gracefully."""
    mock_vectordb.similarity_search.return_value = []
    from agents.retriever import retriever_agent
    result = retriever_agent(["Some question"])
    assert isinstance(result, dict)
    assert result["Some question"] == []

# ── Summarizer ─────────────────────────────────────────────────────────────────

@patch("agents.summarizer.client")
def test_summarizer_returns_string(mock_client):
    """Summarizer should return a non-empty string."""
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="This thesis is about driver behavior analysis.")]
    )
    from agents.summarizer import summarizer_agent
    result = summarizer_agent("What is this about?", {"What is this about?": ["Some chunk"]})
    assert isinstance(result, str)
    assert len(result) > 0

@patch("agents.summarizer.client")
def test_summarizer_includes_question_in_prompt(mock_client):
    """Summarizer should pass the original question to the API."""
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="Answer")]
    )
    from agents.summarizer import summarizer_agent
    summarizer_agent("My specific question", {"My specific question": ["chunk"]})
    call_args = mock_client.messages.create.call_args
    prompt = call_args[1]["messages"][0]["content"]
    assert "My specific question" in prompt