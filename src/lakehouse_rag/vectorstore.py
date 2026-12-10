"""Vector store: Chroma (persistent, local) over the chunked corpus.

Embeddings are computed by our own embedder and passed in explicitly,
so the store never phones home to a default embedding service. The
store is a plain directory under ``data/vectorstore/`` and can be
deleted and rebuilt at any time with ``python scripts/ingest.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import chromadb

from .chunking import Chunk
from .config import COLLECTION_NAME, VECTORSTORE_DIR
from .embeddings import Embedder


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    source_url: str
    text: str
    score: float  # cosine similarity to the query, higher is better


class VectorStore:
    def __init__(self, path: str | None = None, embedder: Embedder | None = None) -> None:
        self.path = path or str(VECTORSTORE_DIR)
        self.embedder = embedder
        self._client = chromadb.PersistentClient(path=self.path)
        self._collection = self._client.get_or_create_collection(name=COLLECTION_NAME)

    def count(self) -> int:
        return self._collection.count()

    def add_chunks(self, chunks: list[Chunk], titles: dict[str, str], sources: dict[str, str]) -> None:
        """Embed and upsert chunks. Re-running is idempotent (same ids)."""
        if not chunks:
            return
        assert self.embedder is not None, "VectorStore needs an embedder to add chunks"
        embeddings = self.embedder.embed([c.text for c in chunks])
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "title": titles.get(c.doc_id, c.doc_id),
                    "source_url": sources.get(c.doc_id, ""),
                }
                for c in chunks
            ],
        )

    def query(self, question: str, top_k: int) -> list[RetrievedChunk]:
        assert self.embedder is not None, "VectorStore needs an embedder to query"
        query_embedding = self.embedder.embed([question])[0]
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        out: list[RetrievedChunk] = []
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]
        ids = results["ids"][0]
        for chunk_id, doc, meta, distance in zip(ids, docs, metas, distances):
            # Chroma returns squared L2 distance on normalised vectors;
            # cosine similarity = 1 - distance / 2.
            score = 1.0 - float(distance) / 2.0
            out.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    source_url=meta["source_url"],
                    text=doc,
                    score=score,
                )
            )
        return out
