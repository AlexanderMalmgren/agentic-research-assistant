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

# ── Analyst ────────────────────────────────────────────────────────────────────

@patch("agents.analyst.client")
def test_analyst_returns_string(mock_client):
    """Analyst should return a non-empty string."""
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="This thesis is about driver behavior analysis.")]
    )
    from agents.analyst import analyst_agent
    result = analyst_agent("What is this about?", {"What is this about?": ["Some chunk"]})
    assert isinstance(result, str)
    assert len(result) > 0

@patch("agents.analyst.client")
def test_analyst_uses_critique_when_provided(mock_client):
    """Analyst should include critique in prompt when revising."""
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="Revised answer.")]
    )
    from agents.analyst import analyst_agent
    analyst_agent("My question", {"My question": ["chunk"]}, critique="You missed X")
    call_args = mock_client.messages.create.call_args
    prompt = call_args[1]["messages"][0]["content"]
    assert "You missed X" in prompt

# ── Critic ─────────────────────────────────────────────────────────────────────

@patch("agents.critic.client")
def test_critic_returns_string(mock_client):
    """Critic should return a non-empty string."""
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="The answer missed the methodology section.")]
    )
    from agents.critic import critic_agent
    result = critic_agent("What is this about?", {"What is this about?": ["chunk"]}, "Some draft")
    assert isinstance(result, str)
    assert len(result) > 0

@patch("agents.critic.client")
def test_critic_receives_analyst_draft(mock_client):
    """Critic should receive the analyst draft in its prompt."""
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="Critique here.")]
    )
    from agents.critic import critic_agent
    critic_agent("Question", {"Question": ["chunk"]}, "This is the analyst draft")
    call_args = mock_client.messages.create.call_args
    prompt = call_args[1]["messages"][0]["content"]
    assert "This is the analyst draft" in prompt

# ── Arbitrator ─────────────────────────────────────────────────────────────────

@patch("agents.arbitrator.client")
def test_arbitrator_returns_string(mock_client):
    """Arbitrator should return a non-empty string."""
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="Final synthesized answer.")]
    )
    from agents.arbitrator import arbitrator_agent
    debate = [
        {"role": "Analyst", "round": 1, "content": "Draft answer"},
        {"role": "Critic", "round": 1, "content": "Critique of draft"}
    ]
    result = arbitrator_agent("What is this about?", {"What is this about?": ["chunk"]}, debate)
    assert isinstance(result, str)
    assert len(result) > 0

@patch("agents.arbitrator.client")
def test_arbitrator_receives_full_debate(mock_client):
    """Arbitrator should receive the full debate history in its prompt."""
    mock_client.messages.create.return_value = MagicMock(
        content=[MagicMock(text="Final answer.")]
    )
    from agents.arbitrator import arbitrator_agent
    debate = [
        {"role": "Analyst", "round": 1, "content": "My draft answer"},
        {"role": "Critic", "round": 1, "content": "My critique"}
    ]
    arbitrator_agent("Question", {"Question": ["chunk"]}, debate)
    call_args = mock_client.messages.create.call_args
    prompt = call_args[1]["messages"][0]["content"]
    assert "My draft answer" in prompt
    assert "My critique" in prompt



# pytest .\testing\unit\