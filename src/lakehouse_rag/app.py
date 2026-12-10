"""FastAPI app: ask questions over the corpus, with a minimal web UI.

Run with:  uvicorn lakehouse_rag.app:app --reload
(after ``python scripts/ingest.py`` has built the vector store; if the
store is missing the app builds it on first start and says so in the
logs.)

Endpoints:
  GET  /            minimal web UI
  GET  /health      {"status": "ok", "chunks": N, "mode": ...}
  POST /ask         {"question": "..."} -> answer + retrieved sources
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .config import PROJECT_ROOT, VECTORSTORE_DIR
from .embeddings import get_embedder
from .llm import get_answerer
from .pipeline import run_ingest
from .qa import QAService
from .vectorstore import VectorStore

_INDEX_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Lakehouse RAG</title>
<style>body{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem}
input{width:100%;padding:.6rem;font-size:1rem}button{padding:.6rem 1rem;margin-top:.5rem}
pre{white-space:pre-wrap;background:#f4f4f4;padding:1rem;border-radius:6px}
small{color:#555}</style></head>
<body>
<h1>Lakehouse RAG</h1>
<p><small>Retrieval-augmented QA over Databricks documentation, stored in Delta Lake
and Chroma. Answers are extractive unless an LLM key is configured.</small></p>
<form id="f"><input id="q" placeholder="Ask a question, e.g. What is Delta Lake?" required>
<button type="submit">Ask</button></form>
<div id="out"></div>
<script>
const f=document.getElementById('f'),o=document.getElementById('out');
f.addEventListener('submit',async e=>{e.preventDefault();
o.innerHTML='<p>Thinking…</p>';
const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({question:document.getElementById('q').value})});
const d=await r.json();
o.innerHTML='<h3>Answer</h3><pre>'+d.answer.replace(/</g,'&lt;')+'</pre>'
+'<p><small>Mode: '+d.mode+'</small></p>'
+'<h3>Retrieved sources</h3>'+d.sources.map(s=>'<p><small><b>'+s.title+
' ('+s.score+')</b><br>'+s.text.slice(0,300).replace(/</g,'&lt;')+'…</small></p>').join('');});
</script></body></html>
"""


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    question: str
    answer: str
    mode: str
    sources: list[dict]


def _build_service() -> QAService:
    if VectorStore().count() == 0:
        print("Vector store is empty — running ingestion first…")
        # Factory: the embedding model is loaded only after Spark has stopped.
        run_ingest(lambda: get_embedder(os.environ.get("EMBEDDER", "sentence-transformers")))
    embedder = get_embedder(os.environ.get("EMBEDDER", "sentence-transformers"))
    store = VectorStore(embedder=embedder)
    return QAService(store=store, answerer=get_answerer())


def create_app(service: QAService | None = None) -> FastAPI:
    app = FastAPI(title="Lakehouse RAG")
    svc = service or _build_service()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _INDEX_HTML

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "chunks": svc.store.count(),
            "mode": svc.answerer.mode,
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        result = svc.ask(req.question)
        return AskResponse(**result.to_dict())

    return app


# Uvicorn imports `app` from this module. It is built lazily via module
# __getattr__ (PEP 562) so importing the module stays cheap and tests
# can inject their own service through create_app().
_app: FastAPI | None = None


def _get_app() -> FastAPI:
    global _app
    if _app is None:
        _app = create_app()
    return _app


def __getattr__(name: str):
    if name == "app":
        return _get_app()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
