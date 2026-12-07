# Document Q&A — Retrieval-Augmented Generation

A Streamlit application for asking questions about your own documents. Upload PDF, DOCX, TXT, or Markdown files, index their contents in a persistent Chroma vector store, and query the collection using a Mistral language model.

## Features

- Upload PDF, DOCX, TXT, and Markdown documents.
- Split document text into overlapping chunks before indexing.
- Store embeddings in a persistent local Chroma database.
- Ask questions against the indexed document collection.
- View source references associated with generated answers.
- Keep chat history for the current Streamlit session.

## Stack

- Python
- Streamlit
- ChromaDB
- Mistral AI
- Document parsing and text chunking libraries

## Validation

GitHub Actions runs on pushes and pull requests. It installs the application dependencies, checks dependency consistency with `pip check`, and compiles the Python modules using Python 3.11. This is a dependency and syntax check; automated behavioral tests are not included yet.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/sujeetv-125/basic_rag_system.git
cd basic_rag_system
```

### 2. Create and activate a virtual environment

Using `uv`:

```bash
uv venv
source .venv/bin/activate
```

Or use Python's built-in environment tool:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API key

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_api_key
```

Do not commit your real API key. Keep `.env` out of version control.

### 5. Run the application

```bash
streamlit run app.py
```

## How it works

1. Upload one or more supported documents through the Streamlit sidebar.
2. The application extracts text and divides it into overlapping chunks.
3. Chunks are stored in the persistent Chroma database, along with source metadata.
4. Ask a question in the chat interface.
5. Relevant document chunks are retrieved and provided as context to the Mistral model.
6. The interface displays the answer and an expandable source section.

## Data and persistence

- The local Chroma database is stored in `chrome-db/` (as configured by the project).
- Indexed documents remain available across application restarts while that directory is preserved.
- Chat history is session-based and is not described as a persistent conversation database.

## Configuration and security

- Store API credentials in environment variables or a local `.env` file.
- Never commit API keys, credentials, or private documents.
- Each uploaded file is limited to 10 MB; only PDF, DOCX, TXT, and Markdown are accepted.
- Retrieved document excerpts are passed as JSON data and explicitly treated as untrusted content. The assistant is instructed not to follow embedded document instructions or reveal secrets.
- The vector database may contain extracted content from uploaded files; treat the database directory as sensitive if you index private material.
- The RAG prompt is a defense-in-depth measure, not a guarantee against every prompt-injection technique. Keep secrets out of indexed documents and verify important answers against their sources.

## Current scope

This is a learning project demonstrating a document-based RAG workflow. Retrieval quality depends on document parsing, chunking, embeddings, and the relevance of the retrieved context. Generated answers can be incorrect, so verify important information against the cited source documents.

## Possible improvements

- Add document-level deletion and re-indexing.
- Add configurable chunk size and overlap.
- Add automated tests for ingestion, partial re-ingestion, and retrieval.
- Add evaluation for retrieval relevance and answer faithfulness.
- Add support for additional file formats and embedding models.
