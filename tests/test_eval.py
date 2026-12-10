"""Tests for the evaluation harness (hashing embedder, real corpus)."""

from lakehouse_rag.evaluate import load_questions, run_eval, score_question


def test_eval_questions_load():
    questions = load_questions()
    assert len(questions) == 8
    assert all(q.gold_doc_id in {"delta-lake", "unity-catalog", "lakeflow-pipelines"} for q in questions)
    assert all(q.expected_keywords for q in questions)


def test_eval_scores_are_bounded_and_reported(qa_service):
    report = run_eval(qa_service)
    assert report.n_questions == 8
    for metric in (
        report.doc_hit_at_1,
        report.doc_recall_at_3,
        report.mrr,
        report.faithfulness,
        report.groundedness,
    ):
        assert 0.0 <= metric <= 1.0
    # The corpus is small and the questions are written from it, so the
    # deterministic embedder should retrieve well.
    assert report.doc_recall_at_3 >= 0.75
    # Faithfulness is lower with the hashing embedder (0.31 measured) than
    # with the real embedding model (0.50 measured with all-MiniLM-L6-v2);
    # the hashing embedder is a fast test stand-in, not the quality bar.
    # The real bar is the gates in scripts/evaluate.py, enforced with the
    # production embedder: hit@1 >= 0.6 and faithfulness >= 0.5.
    assert report.faithfulness >= 0.3


def test_eval_knows_a_good_retrieval_from_a_bad_one(qa_service):
    questions = load_questions()
    good = score_question(qa_service, questions[0])  # "What is Delta Lake?"
    assert good.top_doc_id == "delta-lake"
    assert good.doc_hit_at_1 is True


def test_markdown_report_renders(qa_service):
    report = run_eval(qa_service)
    text = report.to_markdown()
    assert "| Metric | Score |" in text
    assert "hit@1" in text
