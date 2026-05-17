from dotenv import load_dotenv
import anthropic

load_dotenv()

client = anthropic.Anthropic()

def summarizer_agent(original_question: str, retrieved_context: dict) -> str:
    """Takes retrieved chunks and synthesizes them into a coherent answer."""
    
    # Format the context for the prompt
    context_text = ""
    for question, chunks in retrieved_context.items():
        context_text += f"\nSub-question: {question}\n"
        for i, chunk in enumerate(chunks, 1):
            context_text += f"  Source {i}: {chunk}\n"
    
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        system="""You are a research summarizer. You will be given a question, 
        and a set of retrieved text chunks from a document. Your job is to 
        synthesize the chunks into a clear, coherent answer to the original question.
        
        Only use information from the provided chunks. If the chunks do not contain 
        enough information to answer a sub-question, say so explicitly rather than 
        making things up.""",
        messages=[
            {
                "role": "user", 
                "content": f"""Original question: {original_question}

Retrieved context:
{context_text}

Please synthesize this into a clear answer to the original question."""
            }
        ]
    )
    
    return response.content[0].text


if __name__ == "__main__":
    # Test with some dummy retrieved context
    test_question = "What is this thesis about and what conclusions were drawn?"
    test_context = {
        "What is the main topic of the thesis?": [
            "related to the data was that only two of the vehicles were considered to have good enough data to be used for research.",
            "of which was to plot an elbow plot to see if the algorithm would suggest the same numbers of clusters"
        ],
        "What conclusions were drawn?": [
            "6. Conclusion 58",
            "6.1 Discussion, 6.1.1 Result, 6.1.2 Limitations"
        ]
    }
    
    summary = summarizer_agent(test_question, test_context)
    print(f"Question: {test_question}\n")
    print(f"Answer:\n{summary}")