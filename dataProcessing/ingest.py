from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from huggingface_hub import login
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time

load_dotenv()
login(token=os.getenv("HF_TOKEN"))

def load_and_chunk_pdf(file_path: str, splitter: RecursiveCharacterTextSplitter) -> list:
    """Loads and chunks a single PDF — runs in parallel across files."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    chunks = splitter.split_documents(pages)
    print(f"  ✓ {os.path.basename(file_path)} — {len(pages)} pages, {len(chunks)} chunks")
    return chunks

def ingest():
    start = time.time()

    pdf_path = "dataProcessing/docs/"
    files = [
        os.path.join(pdf_path, f)
        for f in os.listdir(pdf_path)
        if f.endswith(".pdf")
    ]

    print(f"Found {len(files)} PDF(s)\n")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    # Load and chunk all PDFs in parallel
    all_chunks = []
    print("Loading and chunking PDFs in parallel...")
    with ThreadPoolExecutor() as executor:
        futures = {executor.submit(load_and_chunk_pdf, f, splitter): f for f in files}
        for future in as_completed(futures):
            try:
                chunks = future.result()
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"  ✗ Error processing {futures[future]}: {e}")

    print(f"\nTotal chunks: {len(all_chunks)}")

    # Add priority docs from each PDF's first page
    print("\nAdding priority documents...")
    priority_docs = []
    for file_path in files:
        loader = PyPDFLoader(file_path)
        first_page = loader.load()[0].page_content
        fname = os.path.basename(file_path)
        priority_docs.extend([
            Document(page_content=first_page, metadata={"importance": "high", "type": "title_page", "source": fname}),
            Document(page_content=f"The authors of this paper are: {first_page}", metadata={"importance": "high", "type": "authors", "source": fname}),
            Document(page_content=f"This paper was written by: {first_page}", metadata={"importance": "high", "type": "authorship", "source": fname}),
            Document(page_content=f"Who wrote this thesis: {first_page}", metadata={"importance": "high", "type": "who_wrote", "source": fname}),
        ])

    all_chunks.extend(priority_docs)
    print(f"Added {len(priority_docs)} priority chunks")

    # Embed and store
    print("\nBuilding vector database...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory="dataProcessing/db"
    )

    elapsed = time.time() - start
    print(f"\nDone! {len(all_chunks)} chunks stored in {elapsed:.1f}s")

if __name__ == "__main__":
    ingest()