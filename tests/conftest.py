"""Shared fixtures: build a small temporary vector store from the real docs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakehouse_rag.chunking import chunk_document  # noqa: E402
from lakehouse_rag.embeddings import HashingEmbedder  # noqa: E402
from lakehouse_rag.llm import ExtractiveAnswerer  # noqa: E402
from lakehouse_rag.pipeline import load_documents  # noqa: E402
from lakehouse_rag.qa import QAService  # noqa: E402
from lakehouse_rag.vectorstore import VectorStore  # noqa: E402


@pytest.fixture(scope="session")
def qa_service(tmp_path_factory):
    """A QA service over the real corpus, embedded with the hashing embedder.

    The hashing embedder keeps this fast and deterministic; the
    sentence-transformers path is covered by test_embeddings.py and by
    the eval run in CI.
    """
    tmp = tmp_path_factory.mktemp("vectorstore")
    docs = load_documents()
    chunks = [c for d in docs for c in chunk_document(d)]
    store = VectorStore(path=str(tmp), embedder=HashingEmbedder())
    store.add_chunks(
        chunks,
        {d.doc_id: d.title for d in docs},
        {d.doc_id: d.source_url for d in docs},
    )
    return QAService(store=store, answerer=ExtractiveAnswerer())
