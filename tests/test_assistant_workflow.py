"""Phase 5 multi-tool routing, LangGraph orchestration and safe follow-ups."""
from __future__ import annotations

import pytest

from olist_logistics import assistant_service as service
from olist_logistics import assistant_workflow as workflow


def test_selects_two_sources():
    assert workflow.select_tools("Which states have late deliveries and poor reviews?") == [
        "regions", "reviews",
    ]


def test_routing_safe_status_questions():
    assert workflow.select_tools("How many approved and rejected cases?") == ["cases"]
    assert service.choose_tool("How many approved cases?")[0] == "cases"


def test_blocks_actual_changes():
    for question in ("Approve case 12", "delete all reviews", "reject the case"):
        with pytest.raises(service.UnsupportedQuestion):
            workflow.select_tools(question)


def test_refuses_unsupported():
    with pytest.raises(service.UnsupportedQuestion):
        workflow.select_tools("What's the live weather outside?")


def test_follow_up_context():
    q = workflow.resolve_followup("What about their reviews?", "Which states have most delays?")
    assert workflow.select_tools(q) == ["regions", "reviews"]
    assert workflow.resolve_followup("Show monthly sales", "Which states have delays?") == "Show monthly sales"


def test_rejects_long_context():
    with pytest.raises(service.UnsupportedQuestion):
        workflow.resolve_followup("What about those?", "states " * 100)


def test_graph_joins_evidence(monkeypatch, tmp_path):
    def fake_run(name, args, raw_dir, db_path):
        return {"source": "synthetic", "tool": name, "value": 5}

    monkeypatch.setattr(service, "run_tool", fake_run)
    monkeypatch.setattr(service, "explain", lambda name, evidence: f"Result from {name}: {evidence['value']}")
    result = workflow.answer_multi_question(
        "Which regions have delays and how do reviews compare?", raw_dir=tmp_path,
    )
    assert result["tools"] == ["regions", "reviews"]
    assert set(result["evidence"]) == {"regions", "reviews"}
    assert "Result from regions" in result["answer"]
    assert "Result from reviews" in result["answer"]
    assert result["answer_mode"] == "deterministic"


def test_llm_fallback_retains_sources(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "run_tool", lambda *a, **k: {"source": "synthetic", "counts": {
        "total": 2, "pending": 0, "needs_information": 1, "approved": 1, "rejected": 0,
    }})
    monkeypatch.setattr(service, "_qwen_paraphrase", lambda q, t, e, f: (f, "fallback"))
    result = workflow.answer_multi_question("How many cases are approved?", raw_dir=tmp_path, use_llm=True)
    assert result["answer_mode"] == "fallback"
    assert result["evidence"]["cases"]["source"] == "synthetic"


def test_uuid_not_exposed_in_unrelated_question():
    assert workflow.select_tools("Which states have most late deliveries?") == ["regions"]
