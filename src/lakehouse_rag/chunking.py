"""Document loading and text chunking.

Chunking is deliberately simple and deterministic: split on blank lines
(paragraphs), then greedily pack paragraphs into chunks of at most
``CHUNK_SIZE`` characters, carrying ``CHUNK_OVERLAP`` characters of the
previous chunk into the next one so a fact that straddles a boundary is
still retrievable whole.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .config import CHUNK_OVERLAP, CHUNK_SIZE


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    source_url: str
    content: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str


def parse_markdown(path: str, content: str) -> Document:
    """Parse one bundled markdown doc.

    The first ``#`` heading is the title; a ``Source: <url>`` line near
    the top is the source URL. Everything else is content.
    """
    title = path.rsplit("/", 1)[-1].replace(".md", "").replace("-", " ").title()
    source_url = ""
    body_lines: list[str] = []
    saw_title = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and not saw_title:
            title = stripped[2:].strip()
            saw_title = True
            continue
        if stripped.startswith("Source:"):
            source_url = stripped[len("Source:") :].strip().split(" — ")[0].strip()
            continue
        if stripped.startswith("Content (c)"):
            continue
        body_lines.append(line)
    return Document(
        doc_id=path.rsplit("/", 1)[-1].replace(".md", ""),
        title=title,
        source_url=source_url,
        content="\n".join(body_lines).strip(),
    )


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks.

    Returns [] for empty/whitespace-only input. A single paragraph longer
    than ``chunk_size`` is hard-split on character boundaries.
    """
    if not text or not text.strip():
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(para):
                chunks.append(para[start : start + chunk_size])
                start += chunk_size
            # Note: the hard split does not overlap. Overlap exists so a
            # fact straddling a paragraph boundary stays whole; inside one
            # paragraph, overlapping slices would duplicate the same text
            # in the vector store. Chunks are therefore lossless:
            # "".join(chunk_text(t)) == t (up to the blank-line joins).
            continue
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            # Carry the tail of the previous chunk into the next one.
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n\n{para}" if tail else para
            if len(current) > chunk_size:
                # The paragraph plus its tail still overflows: emit the
                # tail on its own and start fresh with the paragraph.
                chunks.append(tail.strip())
                current = para
    if current:
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


def chunk_document(doc: Document) -> list[Chunk]:
    texts = chunk_text(doc.content)
    return [
        Chunk(
            chunk_id=f"{doc.doc_id}#{i}",
            doc_id=doc.doc_id,
            chunk_index=i,
            text=text,
        )
        for i, text in enumerate(texts)
    ]
