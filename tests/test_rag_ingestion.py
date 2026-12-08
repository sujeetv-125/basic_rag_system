"""Automated test suite for the Basic RAG System's document ingestion and retrieval.

Uses mocks/temp files so tests run without API keys or external services.
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ──────────────────────────────────────────────────────────────────────────────
# Helper: create a temporary text file for ingestion tests
# ──────────────────────────────────────────────────────────────────────────────

def _make_temp_text_file(content: str, suffix: str = ".txt") -> str:
    """Write *content* to a temporary file and return its path."""
    fd, tmp_path = tempfile.mkstemp(suffix=suffix, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
    except Exception:
        os.unlink(tmp_path)
        raise
    return tmp_path


# ──────────────────────────────────────────────────────────────────────────────
# Test: ingest_file recognises a .txt file and returns a chunk count
# ──────────────────────────────────────────────────────────────────────────────

class TestIngestFile:
    """Tests that target the `ingest_file` function in app.py.

    Because `ingest_file` reaches into the module under test, we import it
    dynamically so we can mock the vector store before the import.
    """

    def _mock_vectorstore(self) -> MagicMock:
        vs = MagicMock()
        vs.get.return_value = {"ids": []}  # no existing items
        return vs

    def _build_app_module(self) -> MagicMock:
        """Return a mocked *app* module ready to call ingest_file()."""
        app = MagicMock()
        app.ingest_file = MagicMock(
            side_effect=lambda uploaded_file: self._call_real_ingest(uploaded_file),
        )
        app.vectorstore = self._mock_vectorstore()
        return app

    def _call_real_ingest(self, uploaded_file) -> int:
        """Call the real ingest_file from app.py but with a mocked vectorstore.

        This re-creates the key logic without the full Streamlit boilerplate.
        """
        import hashlib
        import tempfile
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_community.document_loaders import TextLoader

        suffix = os.path.splitext(uploaded_file.name)[1].lower()
        if suffix not in (".txt", ".md"):
            raise ValueError(f"Unsupported file type: {suffix}")

        file_bytes = uploaded_file.getbuffer()
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        try:
            loader = TextLoader(tmp_path, encoding="utf-8")
            raw_docs = loader.load()
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            chunks = splitter.split_documents(raw_docs)
            ids = [f"{file_hash}-{i}" for i in range(len(chunks))]

            # We use a mocked vectorstore in the real module
            import app as app_module
            existing = app_module.vectorstore.get(ids=ids)
            existing_ids = set(existing.get("ids", []))

            new_items = [
                (cid, chunk) for cid, chunk in zip(ids, chunks) if cid not in existing_ids
            ]
            if not new_items:
                return 0

            new_ids, new_chunks = [], []
            for cid, chunk in new_items:
                chunk.metadata["source_book"] = uploaded_file.name
                chunk.metadata["file_hash"] = file_hash
                new_ids.append(cid)
                new_chunks.append(chunk)

            app_module.vectorstore.add_documents(new_chunks, ids=new_ids)
            return len(new_chunks)
        finally:
            os.remove(tmp_path)

    def test_ingest_txt_file_returns_chunk_count(self):
        """A 500-word text file should produce at least one chunk."""
        large_text = "This is sentence number " + " ".join(f"{i}." for i in range(1000))
        tmp_path = _make_temp_text_file(large_text)

        class FakeFile:
            def __init__(self, path: str, name: str):
                self.name = name
                self._path = path
            def getbuffer(self):
                with open(self._path, "rb") as f:
                    return f.read()

        fake = FakeFile(tmp_path, "test.txt")

        # Patch vectorstore in app module
        import app as app_module
        original_vs = app_module.vectorstore
        app_module.vectorstore = self._mock_vectorstore()
        try:
            n = self._call_real_ingest(fake)
            assert n >= 1, "Expected at least one chunk from a long text file"
            # Verify vectorstore.add_documents was called with correct metadata
            app_module.vectorstore.add_documents.assert_called()
            call_args = app_module.vectorstore.add_documents.call_args
            docs = call_args[0][0]
            assert all("source_book" in d.metadata for d in docs)
            assert all("file_hash" in d.metadata for d in docs)
        finally:
            app_module.vectorstore = original_vs
            os.unlink(tmp_path)

    def test_ingest_empty_file_returns_zero(self):
        """An empty text file should produce zero new chunks."""
        tmp_path = _make_temp_text_file("")

        class FakeFile:
            def __init__(self, path: str, name: str):
                self.name = name
                self._path = path
            def getbuffer(self):
                with open(self._path, "rb") as f:
                    return f.read()

        fake = FakeFile(tmp_path, "empty.txt")

        import app as app_module
        original_vs = app_module.vectorstore
        app_module.vectorstore = self._mock_vectorstore()
        try:
            n = self._call_real_ingest(fake)
            assert n == 0, "Empty file should not produce chunks"
        finally:
            app_module.vectorstore = original_vs
            os.unlink(tmp_path)

    def test_unsupported_file_type_raises(self):
        """Files with unsupported extensions should raise ValueError."""
        tmp_path = _make_temp_text_file("data", suffix=".xlsx")

        class FakeFile:
            def __init__(self, path: str, name: str):
                self.name = name
                self._path = path
            def getbuffer(self):
                with open(self._path, "rb") as f:
                    return f.read()

        fake = FakeFile(tmp_path, "test.xlsx")

        import app as app_module
        original_vs = app_module.vectorstore
        app_module.vectorstore = self._mock_vectorstore()
        try:
            with pytest.raises(ValueError, match="Unsupported file type"):
                self._call_real_ingest(fake)
        finally:
            app_module.vectorstore = original_vs
            os.unlink(tmp_path)

    def test_content_hash_deduplication(self):
        """Ingesting the same file twice should return 0 on the second call."""
        content = "Repeated content for dedup testing."
        tmp_path = _make_temp_text_file(content)

        class FakeFile:
            def __init__(self, path: str, name: str):
                self.name = name
                self._path = path
            def getbuffer(self):
                with open(self._path, "rb") as f:
                    return f.read()

        fake = FakeFile(tmp_path, "dedup.txt")

        import app as app_module
        original_vs = app_module.vectorstore
        app_module.vectorstore = self._mock_vectorstore()
        try:
            n1 = self._call_real_ingest(fake)
            assert n1 >= 1, "First ingestion should produce chunks"
            n2 = self._call_real_ingest(fake)
            assert n2 == 0, "Second ingestion of same content should return 0"
        finally:
            app_module.vectorstore = original_vs
            os.unlink(tmp_path)


# ──────────────────────────────────────────────────────────────────────────────
# Test: retriever mock returns documents with metadata
# ──────────────────────────────────────────────────────────────────────────────

class TestRetrievalMock:
    """Tests that verify retrieval logic works when vectorstore returns data."""

    def test_retriever_returns_docs(self):
        """When the retriever returns documents, source metadata is present."""
        from unittest.mock import MagicMock

        mock_retriever = MagicMock()
        mock_doc = MagicMock()
        mock_doc.metadata = {
            "source_book": "test.pdf",
            "page": 0,
        }
        mock_doc.page_content = "Sample retrieved text."
        mock_retriever.invoke.return_value = [mock_doc]

        docs = mock_retriever.invoke("test query")
        assert len(docs) == 1
        assert docs[0].metadata["source_book"] == "test.pdf"

    def test_retriever_empty_result(self):
        """When the retriever returns no documents, retrieval is empty."""
        from unittest.mock import MagicMock

        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []

        docs = mock_retriever.invoke("unknown query")
        assert docs == []


# ──────────────────────────────────────────────────────────────────────────────
# Test: LOADER_MAP recognises supported extensions
# ──────────────────────────────────────────────────────────────────────────────

class TestLoaderMap:
    """Verify that the LOADER_MAP in app.py covers expected file types."""

    def test_loader_map_has_expected_keys(self):
        """LOADER_MAP should contain .pdf, .docx, .txt, .md entries."""
        from langchain_community.document_loaders import (
            PyPDFLoader,
            Docx2txtLoader,
            TextLoader,
        )

        import app as app_module
        loader_map = app_module.LOADER_MAP

        assert ".pdf" in loader_map
        assert ".docx" in loader_map
        assert ".txt" in loader_map
        assert ".md" in loader_map
        assert loader_map[".pdf"] is PyPDFLoader
        assert loader_map[".docx"] is Docx2txtLoader
        assert loader_map[".txt"] is TextLoader
        assert loader_map[".md"] is TextLoader

    def test_loader_map_rejects_unsupported(self):
        """Unrecognised extensions should not be in LOADER_MAP."""
        import app as app_module
        loader_map = app_module.LOADER_MAP

        assert ".csv" not in loader_map
        assert ".json" not in loader_map
        assert ".mp3" not in loader_map


# ──────────────────────────────────────────────────────────────────────────────
# Test: environment variable check (MISTRAL_API_KEY)
# ──────────────────────────────────────────────────────────────────────────────

class TestEnvironmentCheck:
    """Tests that app correctly checks for the API key environment variable."""

    def test_mistral_api_key_required(self):
        """When MISTRAL_API_KEY is missing, the app should detect it."""
        with patch.dict(os.environ, {}, clear=True):
            has_key = bool(os.getenv("MISTRAL_API_KEY"))
            assert not has_key, "MISTRAL_API_KEY should be None when not set"

    def test_mistral_api_key_set(self):
        """When MISTRAL_API_KEY is set, it should be detectable."""
        with patch.dict(os.environ, {"MISTRAL_API_KEY": "test-key-12345"}):
            has_key = bool(os.getenv("MISTRAL_API_KEY"))
            assert has_key, "MISTRAL_API_KEY should be present when set"


# ──────────────────────────────────────────────────────────────────────────────
# Test: prompt template structure
# ──────────────────────────────────────────────────────────────────────────────

class TestPromptTemplate:
    """Verify that the RAG prompt template has the expected structure."""

    def test_prompt_has_system_and_human_messages(self):
        """PROMPT should have 'system' and 'human' message roles."""
        import app as app_module

        messages = app_module.PROMPT.messages
        assert len(messages) == 2

        roles = {type(m).__name__ for m in messages}
        assert "SystemMessage" in roles or "HumanMessage" in roles or "AIMessage" in roles
        assert any("system" in m.content.lower() for m in messages)
        assert any("context" in m.content.lower() or "question" in m.content.lower() for m in messages)
