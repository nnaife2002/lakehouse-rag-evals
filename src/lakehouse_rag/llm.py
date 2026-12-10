"""Answer generation: an offline extractive mode and an optional real LLM.

The default mode is **extractive** and needs no API key and no network:
the answer is built from the most relevant retrieved sentences, quoted
verbatim, with the source document named. It cannot hallucinate facts
that are not in the corpus — which is the point: in this mode every
claim in the answer is traceable to a retrieved chunk.

If the user sets ``OPENAI_API_KEY`` (and optionally ``OPENAI_BASE_URL``
for any OpenAI-compatible endpoint), the app can instead ask a real
model to answer *using only the retrieved context*. The response always
says which mode produced it. No key is ever bundled with the project.
"""

from __future__ import annotations

import os
import re
from typing import Protocol

from .vectorstore import RetrievedChunk

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class Answerer(Protocol):
    mode: str

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> str: ...


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()]


def _question_terms(question: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2}


class ExtractiveAnswerer:
    """Offline answering: quote the most relevant retrieved sentences."""

    mode = "extractive (offline, no LLM)"

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "I don't have any retrieved context to answer from."
        terms = _question_terms(question)
        scored: list[tuple[int, float, str, RetrievedChunk]] = []
        for chunk in chunks:
            for sentence in _split_sentences(chunk.text):
                words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
                overlap = len(terms & words)
                scored.append((overlap, chunk.score, sentence, chunk))
        # Prefer sentences sharing the most words with the question,
        # then the highest-scoring chunk. Keep the top three, in
        # retrieval order, without repeating a sentence.
        scored.sort(key=lambda item: (-item[0], -item[1]))
        picked: list[tuple[str, RetrievedChunk]] = []
        seen: set[str] = set()
        for overlap, _score, sentence, chunk in scored:
            if overlap == 0 and picked:
                continue
            if sentence in seen:
                continue
            seen.add(sentence)
            picked.append((sentence, chunk))
            if len(picked) == 3:
                break
        if not picked:
            picked = [(s, c) for s, c in [(sc[2], sc[3]) for sc in scored[:1]]]
        lines = [sentence for sentence, _ in picked]
        sources = sorted({c.title for _, c in picked})
        body = " ".join(lines)
        return f"{body}\n\nSource: {', '.join(sources)}"


class OpenAICompatibleAnswerer:
    """Real LLM answering, grounded in retrieved context only."""

    mode = "llm (OpenAI-compatible API)"

    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = os.environ.get("OPENAI_MODEL", model)

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        import httpx

        context = "\n\n".join(
            f"[{c.title}] {c.text}" for c in chunks
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the question using ONLY the context below. "
                    "If the context does not contain the answer, say so. "
                    "Keep the answer to a few sentences and name the source document."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": messages, "temperature": 0},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


def get_answerer() -> Answerer:
    """Use a real LLM only when the user has supplied a key; else extractive."""
    if os.environ.get("OPENAI_API_KEY"):
        return OpenAICompatibleAnswerer()
    return ExtractiveAnswerer()
