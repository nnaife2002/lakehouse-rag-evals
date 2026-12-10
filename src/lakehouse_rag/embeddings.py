"""Embeddings: a real local model and a deterministic fallback.

``SentenceTransformerEmbedder`` is the production path: the
``all-MiniLM-L6-v2`` model runs locally on CPU, no paid API, no data
leaves the machine.

``HashingEmbedder`` is a deterministic, dependency-free fallback used by
the unit tests and as a fast path in CI. It hashes word n-grams into a
fixed-size vector and L2-normalises it, so identical texts always give
identical vectors and similar texts score highly. It is *not* a semantic
model — it is there so the retrieval, QA and eval logic can be tested
quickly and reproducibly without downloading a model.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from .config import EMBEDDING_DIM, EMBEDDING_MODEL

_WORD_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Deterministic hashed bag-of-words embeddings (test/CI fallback)."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float64)
            tokens = _WORD_RE.findall(text.lower())
            for n in (1, 2):  # unigrams + bigrams
                for i in range(len(tokens) - n + 1):
                    gram = " ".join(tokens[i : i + n])
                    idx = int(hashlib.md5(gram.encode()).hexdigest(), 16) % self.dim
                    vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            out.append(vec.tolist())
        return out


class SentenceTransformerEmbedder:
    """Local sentence-transformers embeddings (no paid API)."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self.dim = EMBEDDING_DIM
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [np.asarray(v, dtype=np.float64).tolist() for v in vectors]


class OnnxEmbedder:
    """Local ONNX Runtime embeddings for the same MiniLM model.

    Runs ``all-MiniLM-L6-v2`` through ONNX Runtime directly — the same
    weights, the same 384-dim normalised vectors, but with no torch
    install needed. The model is Xenova's pre-exported ONNX build of
    the same checkpoint, downloaded from Hugging Face Hub on first use
    (``onnx/model.onnx`` plus the tokenizer files).
    """

    # Xenova's pre-exported ONNX build of the same checkpoint, so no
    # PyTorch export step (and no torch) is needed at load time.
    MODEL_ID = "xenova/all-MiniLM-L6-v2"

    def __init__(self, model_id: str = MODEL_ID) -> None:
        self.model_id = model_id
        self.dim = EMBEDDING_DIM
        self._session = None
        self._tokenizer = None

    def _load(self):
        if self._session is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from transformers import AutoTokenizer

            model_path = hf_hub_download(self.model_id, "onnx/model.onnx")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._session = ort.InferenceSession(
                model_path, providers=["CPUExecutionProvider"]
            )
        return self._session, self._tokenizer

    def embed(self, texts: list[str]) -> list[list[float]]:
        session, tokenizer = self._load()
        encoded = tokenizer(texts, padding=True, truncation=True, return_tensors="np")
        input_names = {inp.name for inp in session.get_inputs()}
        feed = {
            key: np.asarray(value)
            for key, value in encoded.items()
            if key in input_names
        }
        (token_embeddings,) = session.run(None, feed)
        token_embeddings = np.asarray(token_embeddings, dtype=np.float64)
        mask = encoded["attention_mask"][..., None].astype(np.float64)
        summed = (token_embeddings * mask).sum(axis=1)
        counts = np.maximum(mask.sum(axis=1), 1e-9)
        mean_pooled = summed / counts
        norms = np.maximum(np.linalg.norm(mean_pooled, axis=1, keepdims=True), 1e-9)
        return (mean_pooled / norms).tolist()


def get_embedder(name: str) -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name == "sentence-transformers":
        return SentenceTransformerEmbedder()
    if name == "onnx":
        return OnnxEmbedder()
    raise ValueError(
        f"Unknown embedder: {name!r} "
        "(expected 'hashing', 'sentence-transformers' or 'onnx')"
    )


def cosine_similarity(a: list[float], b: list[float]) -> float:
    av, bv = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(av) * np.linalg.norm(bv)
    if denom == 0:
        return 0.0
    return float(np.dot(av, bv) / denom)
