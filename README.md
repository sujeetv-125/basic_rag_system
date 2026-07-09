# 📖 Basic_rag_system

A personal RAG (Retrieval-Augmented Generation) assistant with a slick Streamlit UI.
Upload books (PDF, DOCX, TXT, MD), they get embedded into a Chroma vector store,
and you can chat with them using Mistral models.
## first create a virtual enviornment in your system

```
   i have used uv (you should also check it out ).
```
## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file in this folder with:

```
MISTRAL_API_KEY="your_key_here"
```

## Run

```bash
streamlit run app.py
```

## How the "upload a book" role works

- The sidebar has a file uploader restricted to `.pdf`, `.docx`, `.txt`, `.md`.
- Clicking **"Add to Library"** reads each file, splits it into ~1000-character
  overlapping chunks, tags each chunk with its source filename, and adds the
  chunks to the persistent Chroma store (`chrome-db/`).
- Uploaded books persist across app restarts since Chroma writes to disk.
- The sidebar shows a running list ("pills") of books added during the current
  session, so users can see what's been ingested.

## Notes

- The vector store persists in the `chrome-db/` folder (same as your original script).
- Chat history is kept per-session via `st.session_state`.
- Each answer shows an expandable "Sources used" section citing which book/page
  the context came from.
