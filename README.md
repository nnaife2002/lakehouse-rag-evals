# Lakehouse RAG — RAG over a real corpus, with an evaluation harness

A retrieval-augmented generation (RAG) system built the way a data
engineer would build it: documents land in a **Delta Lake lakehouse**
via **PySpark**, are chunked and embedded, indexed in **Chroma**, and
served through a **FastAPI** app. The part most RAG demos skip is the
centrepiece here — an **evaluation harness** that scores retrieval
accuracy and answer faithfulness on every run, and runs in CI on every
change.

> **Honest framing:** this is a personal portfolio project by Ike Emodi,
> Senior Data Engineer, built as part of a 5-day AI Engineer intensive
> (a foundations-to-advanced sprint, not commercial AI experience). The
> corpus is public Databricks documentation; nothing here claims
> production or client work.

## Architecture

```mermaid
flowchart LR
    Docs["Public docs\n(data/docs/*.md)"] --> Spark["PySpark + Delta Lake\nbronze: docs_bronze\nsilver: chunks_silver"]
    Spark --> Embed["Embeddings\nall-MiniLM-L6-v2\n(local, CPU)"]
    Embed --> Chroma[("Chroma\nvector store")]
    Chroma --> QA["QA service\nretrieve top-k → answer"]
    QA --> API["FastAPI app\n/ask · /health · web UI"]
    Q["Eval questions\n(eval/questions.json)"] --> Eval["Evaluation harness\nretrieval + faithfulness"]
    Eval --> QA
    Eval --> Report["eval/results.md\n+ CI gate"]
```

## Stack

| Layer | Technology |
| --- | --- |
| Ingestion / lakehouse | PySpark 3.5, Delta Lake (delta-spark), local mode |
| Chunking | Deterministic paragraph packing, 800 chars with 120 overlap |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (local CPU, no paid API); ONNX-runtime alternative (`EMBEDDER=onnx`, same model, no torch) and a deterministic hashing embedder for tests |
| Vector store | Chroma (persistent, local) |
| Answering | Extractive by default (quotes retrieved sentences, no LLM needed); optional OpenAI-compatible LLM when `OPENAI_API_KEY` is set |
| API | FastAPI + Uvicorn, minimal web UI at `/` |
| Tests / CI | pytest, GitHub Actions (tests + ingest + eval on every push) |

## Quickstart

Requires Python 3.11+ and Java 17 (Spark needs a JVM).

```bash
git clone <your-fork-url> lakehouse-rag-evals
cd lakehouse-rag-evals
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Build the lakehouse (Delta bronze + silver) and the vector store
python scripts/ingest.py

# Ask questions
python scripts/evaluate.py        # run the eval harness
uvicorn lakehouse_rag.app:app --reload   # then open http://127.0.0.1:8000
```

To use a real LLM instead of the offline extractive answerer, set
`OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL` / `OPENAI_MODEL`)
before starting the app. Without a key the app answers extractively
and says so in every response.

## Sample Q&A

Recorded 10 Dec 2026 from the live app in extractive (offline, no
LLM) mode, `EMBEDDER=onnx`. Answers are quoted verbatim from the
retrieved chunks, so list items and headings can appear as-is.

**Q: What is Delta Lake?**

> Delta Lake is the optimized storage layer that provides the
> foundation for tables in a lakehouse on Databricks. Delta Lake is
> open source software that extends Parquet data files with a
> file-based transaction log for ACID transactions and scalable
> metadata handling. Delta Lake is fully compatible with Apache Spark
> APIs, and was developed for tight integration with Structured
> Streaming, allowing you to easily use a single copy of data for
> both batch and streaming operations and providing incremental
> processing at scale.
>
> Source: What is Delta Lake in Databricks? (top chunk score 0.5978)

**Q: What are Lakeflow pipelines used for?**

> Lakeflow pipelines are built on Apache Spark Declarative Pipelines
> and are interoperable with it. - Use streaming tables for
> append-only ingestion and low-latency streaming in Lakeflow
> pipelines. Apache Spark Declarative Pipelines is a declarative
> framework for building batch and streaming data pipelines in SQL
> and Python.
>
> Source: Spark Declarative Pipelines on Lakeflow, What is Delta Lake
> in Databricks?

## Evaluation results

Measured 10 Dec 2026 with `python scripts/evaluate.py --embedder onnx`
(ONNX runtime, same `all-MiniLM-L6-v2` model). Corpus: 3 documents,
22 chunks. CI runs the same harness with the default
sentence-transformers embedder.

| Metric | Score |
| --- | --- |
| Retrieval: gold doc ranked #1 (hit@1) | 0.88 |
| Retrieval: gold doc in top 3 chunks (recall@3) | 0.88 |
| Retrieval: mean reciprocal rank (MRR) | 0.88 |
| Answer faithfulness (expected keywords in answer) | 0.50 |
| Answer groundedness (answer sentences quoted from context) | 0.94 |

| Question | Top doc | Hit@1 | Faithfulness |
| --- | --- | --- | --- |
| What is Delta Lake? | delta-lake | yes | 1.00 |
| What is Unity Catalog? | unity-catalog | yes | 0.75 |
| How does Delta Lake enforce schema on write? | delta-lake | yes | 0.50 |
| What are Lakeflow pipelines used for? | lakeflow-pipelines | yes | 0.75 |
| What is the medallion architecture? | unity-catalog | no | 0.00 |
| What is change data feed in Delta Lake? | delta-lake | yes | 1.00 |
| What auditing capabilities does Unity Catalog provide? | unity-catalog | yes | 0.00 |
| What is liquid clustering in Delta Lake? | delta-lake | yes | 0.00 |

Honest reading: retrieval is strong (7 of 8 questions rank the right
document first). Faithfulness sits exactly on the 0.50 CI gate — the
extractive answerer quotes the most question-relevant sentences, and
for three questions those sentences did not contain the expected
keywords. The medallion-architecture question is also a genuine
retrieval miss: the concept is described across the Delta Lake and
Unity Catalog pages, and the Unity Catalog chunk ranked first. These
are the known weak spots; the next improvement would be a re-ranker
or a larger top-k for the answerer, measured against this same
harness.

The harness (`eval/questions.json`, 8 questions written from the
corpus) scores two things:

- **Retrieval accuracy** — is the gold document ranked #1 (hit@1), is
  it in the top 3 chunks (recall@3), and the mean reciprocal rank.
- **Answer faithfulness** — what fraction of each question's expected
  keywords appear in the generated answer, plus **groundedness**: what
  fraction of the answer's sentences are quoted verbatim from the
  retrieved context (1.0 by construction in extractive mode).

CI fails the build if hit@1 falls below 0.60 or faithfulness below
0.50. The metrics are keyword-based, not LLM-judged, so they run
offline, deterministically, and in CI.

## How it works

1. **Bronze** — `pipeline.build_lakehouse` parses the Markdown docs on
   the driver, stages the rows as JSON lines, and reads them back with
   `spark.read.json` into a Delta table (`docs_bronze`): one row per
   document, exactly as sourced. Staging through JSON keeps the whole
   Spark phase on the JVM — no Python worker subprocess is spawned
   (see "Verification notes").
2. **Silver** — the same run chunks each document deterministically
   and writes `chunks_silver`: one row per chunk, with a stable
   `chunk_id`. Two data-quality checks run on write: no empty chunks,
   no duplicate chunk ids.
3. **Embed & index** — chunks are embedded with a local
   sentence-transformers model and upserted into Chroma. Re-running is
   idempotent (same chunk ids).
4. **Ask** — the QA service embeds the question, retrieves the top-k
   chunks, and answers from them. In extractive mode the answer is
   built from the most question-relevant retrieved sentences, quoted
   verbatim, with the source document named — it cannot invent facts
   that are not in the corpus.
5. **Evaluate** — `scripts/evaluate.py` runs the 8-question harness
   against the live service and writes `eval/results.json` and
   `eval/results.md`.

## Project structure

```
├── data/
│   ├── docs/            # the corpus (public Databricks docs, attributed)
│   ├── sources.md       # where each document came from
│   ├── lakehouse/       # Delta bronze + silver (built by ingest, gitignored)
│   └── vectorstore/     # Chroma store (built by ingest, gitignored)
├── eval/
│   ├── questions.json   # eval set: question, gold doc, expected keywords
│   └── results.md       # latest eval report (generated, gitignored)
├── jars/                # vendored Delta jars (download-jars.sh, gitignored)
├── scripts/
│   ├── ingest.py        # build lakehouse + vector store
│   ├── evaluate.py      # run the eval harness
│   └── download-jars.sh # fetch the Delta jars (Spark can't reach Maven here)
├── .github/workflows/ci.yml  # pytest + ingest + eval on every push
├── requirements.txt         # default deps (sentence-transformers path)
├── requirements-onnx.txt    # lightweight deps (onnxruntime path, no torch)
├── src/lakehouse_rag/
│   ├── chunking.py      # markdown parsing + deterministic chunking
│   ├── embeddings.py    # sentence-transformers + hashing fallback
│   ├── vectorstore.py   # Chroma wrapper
│   ├── llm.py           # extractive answerer + optional OpenAI-compatible LLM
│   ├── qa.py            # retrieve-then-answer service
│   ├── evaluate.py      # eval metrics + report
│   ├── pipeline.py      # Spark/Delta ingestion
│   └── app.py           # FastAPI app + minimal web UI
└── tests/               # pytest: chunking, embeddings, eval, API
```

## Design decisions

- **Delta Lake, not a folder of JSON.** The corpus is small, but the
  point is the pattern: bronze raw, silver cleaned, governed tables
  with quality checks — the same shape as a production lakehouse.
- **Extractive by default.** A portfolio RAG demo that needs an API key
  to run is a demo nobody runs. The extractive mode works offline,
  is fully grounded, and the LLM path is a clearly-labelled option.
- **Keyword-based evals, not LLM-as-judge.** Deterministic, free, and
  CI-friendly. The trade-off is that keyword recall is a proxy for
  answer quality, not a perfect measure — the harness says so.
- **Small, honest corpus.** Three real Databricks documentation pages,
  attributed in `data/sources.md`. The eval questions are written from
  those pages, so every score is checkable by hand.

## Verification notes

Verified end to end on 10 Dec 2026 (Python 3.12.3, Java 17, 8 GB RAM):

- `python scripts/ingest.py --embedder onnx` — 3 docs, 3 bronze rows,
  22 chunks, 22 silver rows, 22 chunks indexed in Chroma.
- `python scripts/evaluate.py --embedder onnx` — hit@1 0.88,
  recall@3 0.88, MRR 0.88, faithfulness 0.50, groundedness 0.94;
  gates pass.
- `pytest -q` — 19 passed, 1 skipped (the sentence-transformers
  embedding test, skipped because torch is not installed here).
- FastAPI smoke test — `GET /health` returns
  `{"status": "ok", "chunks": 22, "mode": "extractive (offline, no LLM)"}`;
  `POST /ask` answers "What is Delta Lake?" and "What are Lakeflow
  pipelines used for?" with sourced, grounded answers (see Sample Q&A).

Two things were **not** verified locally, and are covered by CI instead:

- The default **sentence-transformers / torch** embedding path. The
  torch CPU wheel (~200 MB) could not be downloaded on this machine —
  the egress proxy stalls large downloads — so the local runs above
  used the ONNX path (`EMBEDDER=onnx`, same `all-MiniLM-L6-v2` model
  via onnxruntime, pinned in `requirements-onnx.txt`). The CI workflow
  installs `requirements.txt` and runs ingest + eval with the default
  embedder, so the sentence-transformers path is exercised on every
  push. The `sentence-transformers==5.7.0` pin was chosen because its
  metadata requires `transformers>=4.41,<6.0`, which matches the pinned
  `transformers==4.57.6`; the newer 6.x line needs transformers ≥ 5.
- The **Java version on a fresh machine**: this box needed Java 17
  installed (a Temurin JRE was used here) and the Delta jars vendored
  in `jars/` because Spark's Maven resolver cannot reach Maven Central
  through the egress proxy (`scripts/download-jars.sh` fetches them).

Spark host workarounds in `pipeline.py` (all documented in code):

- Delta jars are put on the driver/executor classpath directly, never
  via `spark.jars` — shipping them over Spark's RPC channel fails on
  this host ("Too large frame").
- All Spark RPC is bound to loopback (`127.0.0.1`); the container's
  external address is fronted by an egress proxy.
- The Spark phase runs entirely on the JVM (rows staged as JSON lines,
  read with `spark.read.json`); no Python worker subprocess is spawned,
  because the worker daemon and workers were repeatedly killed by the
  OOM killer while sibling jobs ran. `spark.python.use.daemon` is also
  set to `false` as a belt-and-braces measure.
- The embedding model is only loaded *after* the Spark session has
  stopped (`run_ingest` takes an embedder factory), so the JVM and the
  model are never resident at the same time; driver memory is 512 MB
  for this tiny corpus.

## What I would do next

- Grow the corpus (more Databricks docs, NHS Digital open-data docs)
  and re-run the evals to watch retrieval hold up at scale.
- Add a re-ranker (cross-encoder) stage and measure the hit@1 lift.
- Add hybrid retrieval (BM25 + vectors) and compare it in the harness.
- Wire the LLM path to a locally-hosted model (e.g. Ollama) so the
  whole system stays offline.
