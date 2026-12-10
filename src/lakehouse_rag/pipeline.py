"""Ingestion pipeline: markdown docs -> Delta Lake (bronze + silver) -> Chroma.

Bronze (``docs_bronze``): one row per source document, exactly as read
from ``data/docs`` — doc_id, title, source_url, content, ingested_at.

Silver (``chunks_silver``): one row per chunk — chunk_id, doc_id,
chunk_index, text. Chunking is deterministic, so re-running ingestion
produces identical silver rows.

The Delta tables live under ``data/lakehouse/`` and can be inspected
with any Delta Lake reader (Spark, DuckDB with the delta extension,
delta-rs). After the silver table is written, the chunks are embedded
and upserted into the Chroma collection under ``data/vectorstore/``.

The corpus is tiny (three documents), so chunking runs on the driver
before Spark starts. On a production-size corpus the chunking step
would run as a Spark UDF instead; the table layouts are designed so
that swap is straightforward.

The rows are staged as JSON lines and read back with
``spark.read.json``, so the whole Spark phase runs on the JVM and no
Python worker subprocess is ever spawned (see ``build_lakehouse``).
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

from .chunking import chunk_document, parse_markdown
from .config import (
    COLLECTION_NAME,
    DOCS_DIR,
    LAKEHOUSE_DIR,
    PROJECT_ROOT,
    SPARK_APP_NAME,
    SPARK_DRIVER_MEMORY,
    VECTORSTORE_DIR,
)
from .embeddings import Embedder
from .vectorstore import VectorStore


def _spark_session():
    import os
    import sys

    # The Python worker daemon is spawned as `python` unless told
    # otherwise; on machines where `python` is not on PATH (only
    # `python3`, or a venv python), the daemon fails to start and the
    # job dies with a broken pipe. Default to this interpreter.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    from pyspark.sql import SparkSession

    jars_dir = PROJECT_ROOT / "jars"
    local_jars = sorted(jars_dir.glob("*.jar")) if jars_dir.exists() else []
    builder = (
        SparkSession.builder.appName(SPARK_APP_NAME)
        .master("local[2]")
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        # Bind all Spark RPC to loopback: on this host the container's
        # external address is fronted by an egress proxy, and binding
        # there makes the RPC handshake receive proxy traffic instead
        # of Spark frames ("Too large frame").
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.local.dir", str(PROJECT_ROOT / ".spark-tmp"))
        # Do not use the Python worker daemon: on this host the daemon
        # socket handshake fails ("daemon unexpectedly quit", broken
        # pipe). Spawning each Python worker directly is slower to
        # start but reliable; it is a documented Spark setting.
        .config("spark.python.use.daemon", "false")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
    )
    if local_jars:
        # Vendored jars (see scripts/download-jars.sh). They are put on
        # the classpath directly rather than via spark.jars, so no jar
        # has to be shipped over Spark's RPC channel at startup — on
        # this host that channel is unreliable (see README).
        classpath = ":".join(str(j) for j in local_jars)
        builder = builder.config("spark.driver.extraClassPath", classpath)
        builder = builder.config("spark.executor.extraClassPath", classpath)
        return builder.getOrCreate()
    from delta import configure_spark_with_delta_pip

    return configure_spark_with_delta_pip(builder).getOrCreate()


def load_documents(docs_dir: Path = DOCS_DIR) -> list:
    docs = []
    for path in sorted(docs_dir.glob("*.md")):
        docs.append(parse_markdown(path.name, path.read_text(encoding="utf-8")))
    return docs


def _write_json_rows(rows: list[dict], path: Path) -> None:
    """Stage rows as JSON lines (one file) for Spark to read back."""
    import json
    import shutil

    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    with open(path / "part-00000.json", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_lakehouse(docs_dir: Path = DOCS_DIR, lakehouse_dir: Path = LAKEHOUSE_DIR) -> dict:
    """Write bronze + silver Delta tables. Returns row counts.

    Rows are staged as JSON lines on the driver and read back with
    ``spark.read.json``, so the Delta writes and the data-quality
    checks all run on the JVM — no Python worker subprocess is ever
    spawned. That matters on a small shared box: the Python worker
    daemon and worker processes were repeatedly killed by the OOM
    killer while sibling jobs were running, while the JVM alone
    (512 MB heap) fits.
    """
    from pyspark.sql import functions as F

    docs = load_documents(docs_dir)
    ingested_at = datetime.now(timezone.utc).isoformat()
    bronze_rows = [
        {
            "doc_id": d.doc_id,
            "title": d.title,
            "source_url": d.source_url,
            "content": d.content,
            "ingested_at": ingested_at,
        }
        for d in docs
    ]
    chunks = [c for d in docs for c in chunk_document(d)]
    silver_rows = [
        {
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "chunk_index": c.chunk_index,
            "text": c.text,
        }
        for c in chunks
    ]

    staging = PROJECT_ROOT / ".spark-tmp" / "staging"
    _write_json_rows(bronze_rows, staging / "bronze")
    _write_json_rows(silver_rows, staging / "silver")

    spark = _spark_session()
    try:
        bronze_path = str(lakehouse_dir / "docs_bronze")
        bronze = spark.read.json(str(staging / "bronze"))
        bronze.write.format("delta").mode("overwrite").save(bronze_path)

        silver_path = str(lakehouse_dir / "chunks_silver")
        silver = spark.read.json(str(staging / "silver"))
        silver.write.format("delta").mode("overwrite").save(silver_path)

        # Data-quality checks: no empty chunks, no duplicate chunk ids.
        assert silver.filter(F.col("text") == "").count() == 0, "empty chunk found"
        assert (
            silver.select("chunk_id").distinct().count() == silver.count()
        ), "duplicate chunk ids"
        return {
            "docs": len(docs),
            "bronze_rows": bronze.count(),
            "chunks": len(chunks),
            "silver_rows": silver.count(),
            "bronze_path": bronze_path,
            "silver_path": silver_path,
        }
    finally:
        spark.stop()


def build_vectorstore(
    embedder: Embedder,
    docs_dir: Path = DOCS_DIR,
    vectorstore_dir: Path = VECTORSTORE_DIR,
) -> dict:
    """Embed the silver chunks and upsert them into Chroma."""
    docs = load_documents(docs_dir)
    chunks = [c for d in docs for c in chunk_document(d)]
    titles = {d.doc_id: d.title for d in docs}
    sources = {d.doc_id: d.source_url for d in docs}
    store = VectorStore(path=str(vectorstore_dir), embedder=embedder)
    store.add_chunks(chunks, titles, sources)
    return {"chunks_indexed": store.count(), "collection": COLLECTION_NAME}


def run_ingest(embedder_factory) -> dict:
    """Run the full ingest: lakehouse first, then the vector store.

    ``embedder_factory`` is a zero-arg callable returning an Embedder (or
    an Embedder instance). The embedder is only created *after* the Spark
    session has stopped, so the embedding model (several hundred MB for
    the ONNX/sentence-transformers runtimes) is never resident at the
    same time as the JVM — this box has 8 GB of RAM and the two together
    starved the Python workers (OOM kills).
    """
    started = time.time()
    lakehouse = build_lakehouse()
    embedder = embedder_factory() if callable(embedder_factory) else embedder_factory
    if not hasattr(embedder, "embed"):
        raise TypeError("run_ingest needs an Embedder or a callable returning one")
    vectors = build_vectorstore(embedder)
    return {**lakehouse, **vectors, "seconds": round(time.time() - started, 1)}
