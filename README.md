
# RAG-Based Question Answering System

An AI-powered document Question Answering System built using Retrieval-Augmented Generation (RAG). It allows users to upload PDF documents, retrieve relevant information through semantic search, and generate context-aware answers using a Large Language Model (LLM).

## Features

- Ask questions about PDF documents.
- Extract and split PDF text into smaller chunks.
- Generate semantic embeddings using HuggingFace.
- Store and retrieve document embeddings using ChromaDB.
- Generate context-aware answers using Groq LLM.
- Interactive conversational interface using Streamlit.
- Maintain chat history during a session.
- Rebuild the knowledge base when documents change.
- Retrieve relevant document sections before generating answers.
- Avoid unsupported answers when information is not available in the retrieved context.

## Technologies Used

- **Programming Language:** Python
- **LLM:** Groq API (GPT-OSS 120B)
- **LLM Integration:** LangChain Groq
- **Framework:** LangChain
- **Frontend:** Streamlit
- **Embeddings:** HuggingFace Sentence Transformers
- **Vector Database:** ChromaDB
- **PDF Processing:** PyPDF
- **Environment Management:** uv

## Project Structure

```text
RAG-Based-Question-Answering-System/
├── app.py
├── rag.py
├── documents/
│   └── sample.pdf
├── chroma_db/
├── .env
├── .gitignore
├── README.md
├── pyproject.toml
└── uv.lock
```

Note: `.env` and `chroma_db/` are local files and should not be committed to GitHub. The sample PDF is optional and should only be included if you have permission to share it.

## Requirements

- Python 3.10 or newer
- uv package manager
- Groq API key
- One or more text-based PDF documents

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/charvithayadavy/RAG-Based-Question-Answering-System.git

cd RAG-Based-Question-Answering-System
```

### 2. Install Dependencies

```bash
uv sync
```

If the Groq integration is not already included, install it using:

```bash
uv add langchain-groq
```

### 3. Configure Environment Variables

Create a `.env` file in the project root directory.

Add the following configuration:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

Replace `your_groq_api_key` with your actual API key generated from:

https://console.groq.com/keys

Never share or commit your API key.

### 4. Add PDF Documents

Create a folder named `documents` in the project root directory.

Place your PDF files inside it:

```text
documents/
├── sample.pdf
└── another_document.pdf
```

Use valid, readable, text-based PDF documents.

### 5. Build the Knowledge Base

Run:

```bash
uv run python rag.py
```

This command:

- Loads PDF documents.
- Extracts and splits text into chunks.
- Generates embeddings using HuggingFace.
- Stores the embeddings in ChromaDB.

The terminal chatbot will then allow you to ask questions. Type `exit` to leave.

### 6. Start the Streamlit Application

Run:

```bash
uv run streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

http://localhost:8501

You can now interact with the chatbot through the web interface.

## How It Works

The application follows a Retrieval-Augmented Generation workflow:

1. **Document Loading:** PDF files are loaded using PyPDFLoader.
2. **Text Splitting:** Documents are divided into smaller chunks using RecursiveCharacterTextSplitter.
3. **Embedding Generation:** HuggingFace converts text chunks into numerical vector representations.
4. **Vector Storage:** ChromaDB stores the generated embeddings locally.
5. **Semantic Retrieval:** Relevant document chunks are retrieved based on the user's question.
6. **Prompt Construction:** The retrieved context and user question are combined into a prompt.
7. **Answer Generation:** Groq LLM generates a context-aware answer using the retrieved information.
8. **User Interface:** Streamlit displays the conversation and generated responses.

## Configuration

The current RAG pipeline uses:

| Configuration | Value |
|---|---|
| Chunk Size | 1000 characters |
| Chunk Overlap | 150 characters |
| Retrieved Chunks | 4 |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| LLM Provider | Groq |
| LLM Model | `openai/gpt-oss-120b` |
| Vector Database | ChromaDB |

These settings can be modified in `rag.py`.

## Testing

The application can be tested using questions related to the uploaded PDF documents.

Example questions:

- What are the main topics discussed in the document?
- Summarize the key information.
- What information does the document provide about a particular topic?
- Is a particular detail mentioned in the uploaded document?

The system is designed to indicate when the requested information cannot be found in the retrieved document context.

## Troubleshooting

### Groq API Key Error

Make sure your `.env` file contains a valid `GROQ_API_KEY`.

### No PDF Files Found

Ensure that valid PDF files are placed inside the `documents` folder.

### Knowledge Base Not Found

Build the vector database by running:

```bash
uv run python rag.py
```

You can also use the **Rebuild Knowledge Base** button in the Streamlit sidebar.

### PDF Parsing Error

Make sure the file is a genuine, readable PDF rather than a text or Markdown file renamed with a `.pdf` extension.

### Groq API Error

Check your API key, model availability, account usage limits, and API access.

### Port Already in Use

Run Streamlit on another port:

```bash
uv run streamlit run app.py --server.port 8502
```

## Security

- Never upload your `.env` file to GitHub.
- Never publish API keys or other credentials.
- Do not commit private or confidential documents.
- Review PDF contents before sharing them publicly.
- Keep generated vector database files out of version control.

## Future Improvements

- Upload PDF files directly through the Streamlit interface.
- Display source documents and page numbers with answers.
- Support multiple document collections.
- Improve document indexing and vector database updates.
- Add conversation memory and user authentication.
- Evaluate retrieval quality and answer relevance.

## Acknowledgements

This project was adapted from an existing public RAG chatbot repository.

Original source repository: [Insert the original repository URL here]

The original author and applicable license are acknowledged. Additional modifications and testing should be documented accurately.

## Author

**Charvitha Yadav**

- GitHub: https://github.com/charvithayadavy
- LinkedIn: https://www.linkedin.com/in/charvithayadavy-yelika-46a98332b
