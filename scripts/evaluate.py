#!/usr/bin/env python3
"""Run the evaluation harness and write the report.

Usage:
    python scripts/evaluate.py [--embedder sentence-transformers|hashing]

Writes eval/results.json and eval/results.md, prints the markdown table,
and exits non-zero if the quality gates fail (see
lakehouse_rag.evaluate.MIN_DOC_HIT_AT_1 / MIN_FAITHFULNESS).

If the vector store is empty, ingestion runs first.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lakehouse_rag.config import EVAL_DIR, VECTORSTORE_DIR  # noqa: E402
from lakehouse_rag.embeddings import get_embedder  # noqa: E402
from lakehouse_rag.evaluate import load_questions, run_eval  # noqa: E402
from lakehouse_rag.llm import get_answerer  # noqa: E402
from lakehouse_rag.pipeline import run_ingest  # noqa: E402
from lakehouse_rag.qa import QAService  # noqa: E402
from lakehouse_rag.vectorstore import VectorStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedder",
        default=os.environ.get("EMBEDDER", "sentence-transformers"),
        choices=["sentence-transformers", "onnx", "hashing"],
    )
    args = parser.parse_args()

    if VectorStore().count() == 0:
        print("Vector store is empty — running ingestion first…")
        # Factory: the embedding model is loaded only after Spark has stopped.
        run_ingest(lambda: get_embedder(args.embedder))
    embedder = get_embedder(args.embedder)
    store = VectorStore(embedder=embedder)

    service = QAService(store=store, answerer=get_answerer())
    report = run_eval(service, load_questions())

    (EVAL_DIR / "results.json").write_text(
        json.dumps(report.to_dict(), indent=2), encoding="utf-8"
    )
    (EVAL_DIR / "results.md").write_text(report.to_markdown(), encoding="utf-8")
    print(report.to_markdown())
    print(f"Passed: {report.passed}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
