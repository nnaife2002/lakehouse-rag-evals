"""Question answering: retrieve, then answer from the retrieved context."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .config import TOP_K
from .llm import Answerer
from .vectorstore import RetrievedChunk, VectorStore


@dataclass
class Answer:
    question: str
    answer: str
    mode: str
    sources: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


class QAService:
    def __init__(self, store: VectorStore, answerer: Answerer) -> None:
        self.store = store
        self.answerer = answerer

    def ask(self, question: str, top_k: int = TOP_K) -> Answer:
        chunks = self.store.query(question, top_k=top_k)
        text = self.answerer.answer(question, chunks)
        sources = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "title": c.title,
                "source_url": c.source_url,
                "score": round(c.score, 4),
                "text": c.text,
            }
            for c in chunks
        ]
        return Answer(
            question=question,
            answer=text,
            mode=self.answerer.mode,
            sources=sources,
        )


def top_doc(chunks: list[RetrievedChunk]) -> str | None:
    """Doc id of the best-scoring retrieved chunk, or None."""
    return chunks[0].doc_id if chunks else None
