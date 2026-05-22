from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import os

load_dotenv()

from huggingface_hub import login
import os

login(token=os.getenv("HF_TOKEN"))

pdf_path = "dataProcessing/docs/"
files = [f for f in os.listdir(pdf_path) if f.endswith(".pdf")]

print(f"Found {len(files)} PDF(s): {files}")

documents = []
for file in files:
    loader = PyPDFLoader(os.path.join(pdf_path, file))
    documents.extend(loader.load())

print(f"Loaded {len(documents)} pages")

# Extract first page as a special high priority document
first_page = documents[0].page_content

# Create multiple copies of the first page with different metadata
# so it gets retrieved for many types of questions
priority_docs = [
    Document(page_content=first_page, metadata={"importance": "high", "type": "title_page"}),
    Document(page_content=first_page, metadata={"importance": "high", "type": "authors"}),
    Document(page_content=first_page, metadata={"importance": "high", "type": "abstract"}),
]

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)
chunks = splitter.split_documents(documents)

# Add priority docs to the chunks
chunks.extend(priority_docs)

print(f"Split into {len(chunks)} chunks (+ {len(priority_docs)} priority chunks)")

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="dataProcessing/db"
)

print("Vector database created and saved to dataProcessing/db")