
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# Project paths
DOCUMENTS_DIR = Path("documents")
VECTORSTORE_DIR = Path("chroma_db")

# Groq configuration
MODEL_NAME = "openai/gpt-oss-120b"


def get_embeddings():
    """Initialize HuggingFace embeddings."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def create_vectorstore():
    """Load PDFs, split text, and store embeddings in ChromaDB."""

    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError(
            f"Create the '{DOCUMENTS_DIR}' folder and add a PDF."
        )

    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in '{DOCUMENTS_DIR}'."
        )

    documents = []

    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file))
        documents.extend(loader.load())

    # Remove empty pages
    documents = [
        doc for doc in documents
        if doc.page_content.strip()
    ]

    if not documents:
        raise ValueError(
            "No readable text found. Check whether your PDF is scanned."
        )

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )

    chunks = splitter.split_documents(documents)

    # Generate embeddings
    embeddings = get_embeddings()

    # Store embeddings in ChromaDB
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTORSTORE_DIR),
    )

    print(f"Loaded {len(pdf_files)} PDF file(s).")
    print(f"Created {len(chunks)} text chunks.")

    return vectorstore


def load_vectorstore():
    """Load the existing ChromaDB vector database."""

    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError(
            "Vector database not found. Build the knowledge base first."
        )

    embeddings = get_embeddings()

    return Chroma(
        persist_directory=str(VECTORSTORE_DIR),
        embedding_function=embeddings,
    )


def ask_question(question: str, vectorstore=None) -> str:
    """Retrieve relevant document chunks and answer using Groq."""

    if not question.strip():
        return "Please enter a question."

    groq_api_key = os.getenv("GROQ_API_KEY")

    if not groq_api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to your .env file."
        )

    if vectorstore is None:
        vectorstore = load_vectorstore()

    # Step 1: Retrieve relevant document chunks
    retrieved_docs = vectorstore.similarity_search(
        question,
        k=4
    )

    if not retrieved_docs:
        return "I couldn't find relevant information in your documents."

    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown document')}, "
        f"Page: {doc.metadata.get('page', 'Unknown')}\n"
        f"{doc.page_content}"
        for doc in retrieved_docs
    )

    # Step 2: Initialize Groq LLM
    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0,
        api_key=groq_api_key,
    )

    # Step 3: Create the prompt
    prompt = f"""
You are a helpful document question-answering assistant.

Answer the question using only the document context provided below.

Instructions:
1. Give clear and accurate answers.
2. Do not invent facts or information.
3. If the answer is not available in the context,
   clearly state that it was not found in the uploaded documents.
4. Keep the answer relevant to the user's question.

Document Context:
{context}

Question:
{question}

Answer:
"""

    # Step 4: Generate the answer
    response = llm.invoke(prompt)

    return response.content


if __name__ == "__main__":

    create_vectorstore()
    vectorstore = load_vectorstore()

    while True:
        query = input("\nAsk a question (or type 'exit'): ").strip()

        if query.lower() == "exit":
            break

        try:
            answer = ask_question(query, vectorstore)
            print(f"\nAnswer:\n{answer}")

        except Exception as exc:
            print(f"\nError: {exc}")
