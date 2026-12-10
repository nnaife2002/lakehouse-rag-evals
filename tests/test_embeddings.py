"""Tests for both embedders."""

import numpy as np
import pytest

from lakehouse_rag.embeddings import (
    HashingEmbedder,
    OnnxEmbedder,
    SentenceTransformerEmbedder,
    cosine_similarity,
    get_embedder,
)


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder()
    a = embedder.embed(["Delta Lake is the storage layer"])[0]
    b = embedder.embed(["Delta Lake is the storage layer"])[0]
    assert a == b
    assert len(a) == 384
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-9


def test_hashing_embedder_similar_texts_score_higher():
    embedder = HashingEmbedder()
    query, close, far = embedder.embed(
        [
            "Delta Lake ACID transactions",
            "Delta Lake ACID transactions and Parquet files",
            "Baking sourdough bread at home",
        ]
    )
    assert cosine_similarity(query, close) > cosine_similarity(query, far)


def test_cosine_similarity_edge_cases():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_get_embedder_rejects_unknown_names():
    try:
        get_embedder("nope")
    except ValueError as exc:
        assert "Unknown embedder" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_sentence_transformer_embedder_shape():
    pytest.importorskip("torch")
    embedder = SentenceTransformerEmbedder()
    vectors = embedder.embed(["Delta Lake is the storage layer"])
    assert len(vectors) == 1
    assert len(vectors[0]) == 384
    assert abs(float(np.linalg.norm(vectors[0])) - 1.0) < 1e-5


def test_onnx_embedder_shape_and_similarity():
    pytest.importorskip("transformers")
    pytest.importorskip("onnxruntime")
    embedder = OnnxEmbedder()
    query, close, far = embedder.embed(
        [
            "Delta Lake ACID transactions",
            "Delta Lake ACID transactions and Parquet files",
            "Baking sourdough bread at home",
        ]
    )
    assert len(query) == 384
    assert abs(float(np.linalg.norm(query)) - 1.0) < 1e-5
    assert cosine_similarity(query, close) > cosine_similarity(query, far)
