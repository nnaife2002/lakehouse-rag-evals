"""Shared configuration for lakehouse-rag-evals.

All paths are resolved relative to the project root so the package works
from a clean clone, from any working directory.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
LAKEHOUSE_DIR = DATA_DIR / "lakehouse"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
EVAL_DIR = PROJECT_ROOT / "eval"

# Embedding model: small, fast, runs locally on CPU, no paid API.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Chunking: character-based with overlap, so a fact split across a
# boundary still lands whole in at least one chunk.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# Retrieval
TOP_K = 4
COLLECTION_NAME = "lakehouse_docs"

# Spark (local mode, small data — keep the footprint modest).
SPARK_APP_NAME = "lakehouse-rag-ingest"
SPARK_DRIVER_MEMORY = "512m"  # sample corpus is tiny; raise for a bigger one
DELTA_VERSION = "3.2.1"  # delta-spark version; must match pyspark major line

# App
APP_HOST = "127.0.0.1"
APP_PORT = 8000
