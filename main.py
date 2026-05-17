from dotenv import load_dotenv
from agents.planner import planner_agent
from agents.retriever import retriever_agent
from agents.summarizer import summarizer_agent

load_dotenv()

def run_pipeline(question: str):
    #print("="*50)
    #print(f"Question: {question}")
    #print("="*50)

    # Step 1 - Planner
    #print("\n[Planner Agent] Breaking down question...")
    sub_questions = planner_agent(question)
    #for i, q in enumerate(sub_questions, 1):
        #print(f"  {i}. {q}")

    # Step 2 - Retriever
    #print("\n[Retriever Agent] Searching local documents...")
    context = retriever_agent(sub_questions)
    total_chunks = sum(len(c) for c in context.values())
    #print(f"  Retrieved {total_chunks} chunks across {len(sub_questions)} sub-questions")

    # Step 3 - Summarizer
    #print("\n[Summarizer Agent] Synthesizing answer...")
    answer = summarizer_agent(question, context)

    #print("\n" + "="*50)
    print("FINAL ANSWER:")
    print("="*50)
    print(answer)

if __name__ == "__main__":
    print("="*50)
    print("  Multi-Agent Research Assistant")
    print("="*50)
    print("Type your question below. Type 'quit' to exit.\n")
    
    while True:
        question = input("Question: ").strip()
        
        if not question:
            continue
        
        if question.lower() == "quit":
            print("Goodbye!")
            break
        
        run_pipeline(question)
        print()