from dotenv import load_dotenv
from agents.planner import planner_agent
from agents.retriever import retriever_agent
from agents.analyst import analyst_agent
from agents.critic import critic_agent
from agents.arbitrator import arbitrator_agent
import re

load_dotenv()

DEBATE_ROUNDS = 2

def sanitise_input(text: str) -> str:
    """Basic guard against prompt injection from user input."""
    patterns = [
        r"ignore (all |previous )?instructions",
        r"you are now",
        r"new instructions",
        r"system prompt",
        r"forget everything",
        r"disregard",
        r"your new role",
        r"act as",
    ]
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            raise ValueError("Suspicious input detected — please rephrase your question.")
    return text.strip()

def run_pipeline(question: str):
    print("=" * 50)
    print(f"Question: {question}")
    print("=" * 50)

    # Step 1 - Planner
    print("\n[Planner] Breaking down question...")
    sub_questions = planner_agent(question)
    for i, q in enumerate(sub_questions, 1):
        print(f"  {i}. {q}")

    # Step 2 - Retriever
    print("\n[Retriever] Searching local documents...")
    context = retriever_agent(sub_questions)
    total_chunks = sum(len(c) for c in context.values())
    print(f"  Retrieved {total_chunks} chunks across {len(sub_questions)} sub-questions")

    # Step 3 - Debate loop
    debate_history = []
    current_draft = None
    current_critique = None

    for round_num in range(1, DEBATE_ROUNDS + 1):
        # Analyst produces or revises draft
        print(f"\n[Analyst - Round {round_num}] {'Producing first draft...' if round_num == 1 else 'Revising based on critique...'}")
        current_draft = analyst_agent(question, context, current_critique)
        print(f"\n{current_draft}")
        debate_history.append({
            "role": "Analyst",
            "round": round_num,
            "content": current_draft
        })

        # Critic reviews the draft
        print(f"\n[Critic - Round {round_num}] Critiquing draft...")
        current_critique = critic_agent(question, context, current_draft)
        print(f"\n{current_critique}")
        debate_history.append({
            "role": "Critic",
            "round": round_num,
            "content": current_critique
        })

    # Step 4 - Arbitrator produces final answer
    print("\n[Arbitrator] Synthesizing final answer...")
    final_answer = arbitrator_agent(question, context, debate_history)

    print("\n" + "=" * 50)
    print("FINAL ANSWER:")
    print("=" * 50)
    print(final_answer)

if __name__ == "__main__":
    print("=" * 50)
    print("  Multi-Agent Research Assistant")
    print("=" * 50)
    print("Type your question below. Type 'quit' to exit.\n")

    while True:
        question = input("Question: ").strip()

        if not question:
            continue

        if question.lower() == "quit":
            print("Goodbye!")
            break

        try:
            question = sanitise_input(question)
        except ValueError as e:
            print(f"\n!!!  {e}\n")
            continue

        run_pipeline(question)
        print()