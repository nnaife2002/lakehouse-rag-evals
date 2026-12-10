#!/usr/bin/env python3
"""Build the lakehouse (Delta bronze + silver) and the Chroma vector store.

Usage:
    python scripts/ingest.py [--embedder sentence-transformers|hashing]

The sentence-transformers embedder downloads the all-MiniLM-L6-v2 model
(~90 MB) on first use. The hashing embedder is a fast deterministic
fallback for tests and CI smoke runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakehouse_rag.embeddings import get_embedder  # noqa: E402
from lakehouse_rag.pipeline import run_ingest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedder",
        default="sentence-transformers",
        choices=["sentence-transformers", "onnx", "hashing"],
    )
    args = parser.parse_args()
    # Pass a factory, not an instance: run_ingest builds the lakehouse
    # (Spark) first and only loads the embedding model once the JVM is gone.
    summary = run_ingest(lambda: get_embedder(args.embedder))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
