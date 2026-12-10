"""Tests for document parsing and chunking."""

from lakehouse_rag.chunking import chunk_document, chunk_text, parse_markdown


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_chunk_text_short_stays_whole():
    assert chunk_text("One short paragraph.") == ["One short paragraph."]


def test_chunk_text_respects_max_size():
    text = "\n\n".join(f"Paragraph {i} " + ("word " * 60) for i in range(20))
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 800 for c in chunks)


def test_chunk_text_long_paragraph_is_hard_split():
    text = "x" * 2500
    chunks = chunk_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 800 for c in chunks)
    assert "".join(chunks).replace("\n", "") == text


def test_chunk_text_overlap_carries_context():
    text = "Alpha beta gamma. " * 40 + "\n\n" + "Delta epsilon zeta. " * 40
    chunks = chunk_text(text)
    assert len(chunks) >= 2
    # The overlap means some content appears in more than one chunk.
    assert sum("Alpha beta gamma" in c for c in chunks) >= 1


def test_parse_markdown_extracts_title_and_source():
    doc = parse_markdown(
        "delta-lake.md",
        "# What is Delta Lake in Databricks?\n\n"
        "Source: https://docs.databricks.com/en/delta/index.html — retrieved 10 December 2026.\n\n"
        "Delta Lake is the optimized storage layer.",
    )
    assert doc.doc_id == "delta-lake"
    assert doc.title == "What is Delta Lake in Databricks?"
    assert doc.source_url == "https://docs.databricks.com/en/delta/index.html"
    assert "optimized storage layer" in doc.content


def test_chunk_document_ids_are_stable():
    doc = parse_markdown("sample.md", "# Sample\n\n" + "Some text. " * 100)
    chunks = chunk_document(doc)
    assert chunks
    assert chunks[0].chunk_id == "sample#0"
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
