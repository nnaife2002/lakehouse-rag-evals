"""Evaluation harness: retrieval accuracy + answer faithfulness.

Metrics, per question:
  - doc_hit_at_1: the top retrieved chunk comes from the gold document.
  - doc_recall_at_3: the gold document appears among the top-3 chunks.
  - mrr: reciprocal rank of the first chunk from the gold document.
  - faithfulness: fraction of the question's expected keywords that
    appear in the generated answer (case-insensitive substring match).
  - groundedness: fraction of the answer's sentences that appear
    verbatim in the retrieved context. In extractive mode this is 1.0
    by construction; for an LLM answer it measures how much of the
    answer is actually quoted from the corpus.

The harness is deliberately keyword-based rather than LLM-judged, so
it runs offline, deterministically, and in CI on every change.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import EVAL_DIR
from .qa import QAService

# CI gates: the run fails if the mean of either headline metric falls
# below these values. They were set from the first measured run (see
# README) with a small margin, so a regression fails loudly.
MIN_DOC_HIT_AT_1 = 0.6
MIN_FAITHFULNESS = 0.5


@dataclass
class EvalQuestion:
    id: str
    question: str
    gold_doc_id: str
    expected_keywords: list[str]


@dataclass
class QuestionResult:
    id: str
    question: str
    gold_doc_id: str
    top_doc_id: str | None
    doc_hit_at_1: bool
    doc_recall_at_3: bool
    reciprocal_rank: float
    faithfulness: float
    groundedness: float
    answer: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvalReport:
    n_questions: int
    doc_hit_at_1: float
    doc_recall_at_3: float
    mrr: float
    faithfulness: float
    groundedness: float
    passed: bool
    results: list[QuestionResult]

    def to_dict(self) -> dict:
        return {
            "n_questions": self.n_questions,
            "doc_hit_at_1": round(self.doc_hit_at_1, 4),
            "doc_recall_at_3": round(self.doc_recall_at_3, 4),
            "mrr": round(self.mrr, 4),
            "faithfulness": round(self.faithfulness, 4),
            "groundedness": round(self.groundedness, 4),
            "passed": self.passed,
            "results": [r.to_dict() for r in self.results],
        }

    def to_markdown(self) -> str:
        lines = [
            "# Evaluation results",
            "",
            f"Questions: {self.n_questions}",
            "",
            "| Metric | Score |",
            "| --- | --- |",
            f"| Retrieval: gold doc ranked #1 (hit@1) | {self.doc_hit_at_1:.2f} |",
            f"| Retrieval: gold doc in top 3 chunks (recall@3) | {self.doc_recall_at_3:.2f} |",
            f"| Retrieval: mean reciprocal rank (MRR) | {self.mrr:.2f} |",
            f"| Answer faithfulness (expected keywords in answer) | {self.faithfulness:.2f} |",
            f"| Answer groundedness (answer sentences quoted from context) | {self.groundedness:.2f} |",
            "",
            "| Question | Top doc | Hit@1 | Faithfulness |",
            "| --- | --- | --- | --- |",
        ]
        for r in self.results:
            lines.append(
                f"| {r.question} | {r.top_doc_id} | "
                f"{'yes' if r.doc_hit_at_1 else 'no'} | {r.faithfulness:.2f} |"
            )
        return "\n".join(lines) + "\n"


def load_questions(path: Path = EVAL_DIR / "questions.json") -> list[EvalQuestion]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalQuestion(**item) for item in raw]


def _groundedness(answer: str, chunks: list) -> float:
    """Fraction of answer sentences found verbatim in retrieved context."""
    import re

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    # Drop the trailing "Source: ..." line the extractive answerer adds.
    sentences = [s for s in sentences if not s.startswith("Source:")]
    if not sentences:
        return 0.0
    context = "\n".join(c.text for c in chunks)
    hits = sum(1 for s in sentences if s in context)
    return hits / len(sentences)


def score_question(service: QAService, q: EvalQuestion, top_k: int = 4) -> QuestionResult:
    chunks = service.store.query(q.question, top_k=top_k)
    answer = service.ask(q.question, top_k=top_k)
    top_doc = chunks[0].doc_id if chunks else None
    doc_ids = [c.doc_id for c in chunks]
    rank = next((i + 1 for i, d in enumerate(doc_ids) if d == q.gold_doc_id), None)
    answer_lower = answer.answer.lower()
    keywords = [k.lower() for k in q.expected_keywords]
    faithfulness = (
        sum(1 for k in keywords if k in answer_lower) / len(keywords) if keywords else 0.0
    )
    return QuestionResult(
        id=q.id,
        question=q.question,
        gold_doc_id=q.gold_doc_id,
        top_doc_id=top_doc,
        doc_hit_at_1=top_doc == q.gold_doc_id,
        doc_recall_at_3=q.gold_doc_id in doc_ids[:3],
        reciprocal_rank=1.0 / rank if rank else 0.0,
        faithfulness=faithfulness,
        groundedness=_groundedness(answer.answer, chunks),
        answer=answer.answer,
    )


def run_eval(service: QAService, questions: list[EvalQuestion] | None = None) -> EvalReport:
    questions = questions or load_questions()
    results = [score_question(service, q) for q in questions]
    n = len(results)
    report = EvalReport(
        n_questions=n,
        doc_hit_at_1=sum(r.doc_hit_at_1 for r in results) / n,
        doc_recall_at_3=sum(r.doc_recall_at_3 for r in results) / n,
        mrr=sum(r.reciprocal_rank for r in results) / n,
        faithfulness=sum(r.faithfulness for r in results) / n,
        groundedness=sum(r.groundedness for r in results) / n,
        passed=False,
        results=results,
    )
    report.passed = (
        report.doc_hit_at_1 >= MIN_DOC_HIT_AT_1
        and report.faithfulness >= MIN_FAITHFULNESS
    )
    return report
