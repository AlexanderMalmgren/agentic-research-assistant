from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

from huggingface_hub import login
import os

login(token=os.getenv("HF_TOKEN"))

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vectordb = Chroma(
    persist_directory="dataProcessing/db",
    embedding_function=embeddings
)

def retriever_agent(sub_questions: list[str], k: int = 5) -> dict:
    """Takes sub-questions and retrieves relevant chunks for each."""
    
    results = {}
    
    for question in sub_questions:
        chunks = vectordb.similarity_search(question, k=k)
        results[question] = [chunk.page_content for chunk in chunks]
    
    return results


if __name__ == "__main__":
    # Test with some sample sub-questions
    test_questions = [
        "What is the main topic of the thesis?",
        "What methodology was used?",
        "What conclusions were drawn?"
    ]
    
    retrieved = retriever_agent(test_questions)
    
    for question, chunks in retrieved.items():
        print(f"\nQuestion: {question}")
        print("Retrieved chunks:")
        for i, chunk in enumerate(chunks, 1):
            print(f"  Chunk {i}: {chunk[:200]}...")