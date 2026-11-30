"""Synthetic tests for read-only assistant routing and evidence."""
import pandas as pd
import pytest

from olist_logistics import assistant_service as service
from olist_logistics.case_store import create_priority_cases, review_case


def test_routes():
    assert service.choose_tool("How many pending cases?")[0] == "cases"
    assert service.choose_tool("Which states have delays?")[0] == "regions"
    assert service.choose_tool("What are customer reviews like?")[0] == "reviews"
    assert service.choose_tool("Show monthly sales")[0] == "sales"


def test_unsupported_and_length():
    with pytest.raises(service.UnsupportedQuestion):
        service.choose_tool("Delete every review")
    with pytest.raises(service.UnsupportedQuestion):
        service.choose_tool("x" * 501)


def test_unknown_tool(tmp_path):
    with pytest.raises(service.UnsupportedQuestion):
        service.run_tool("execute_sql", {"sql": "DROP TABLE cases"}, tmp_path)


def test_case_summary_empty(tmp_path):
    output = service.answer_question("How many pending cases?", db_path=tmp_path / "cases.sqlite3")
    assert output["answer_mode"] == "deterministic"
    assert output["evidence"]["counts"]["total"] == 0


def test_case_evidence_excludes_notes(tmp_path):
    db = tmp_path / "cases.sqlite3"
    investigation = {"ranking": {"model": "test", "ranked_shipments": [
        {"order_id": "ORDER-1", "delay_risk_score": 0.6, "priority_investigation": True}
    ]}, "verified_findings": [], "ai_analysis": None, "ai_status": "unavailable"}
    case = create_priority_cases(investigation, db)[0]
    review_case(case["id"], "needs_information", "analyst", "PRIVATE REVIEW NOTE", db)
    result = service.answer_question(f"Show case {case['id']}", db_path=db)
    assert result["evidence"]["review_events"] == 1
    assert "PRIVATE REVIEW NOTE" not in str(result)
    assert result["tool"] == "case_detail"


def fake_mart():
    return pd.DataFrame({
        "order_id": ["a", "b", "c"],
        "late_delivery": pd.Series([True, False, True], dtype="boolean"),
        "customer_state": ["SP", "RJ", "SP"],
        "purchase_month": ["2018-01", "2018-01", "2018-02"],
        "total_item_value": [10.0, 20.0, 30.0],
    })


def test_regions(monkeypatch):
    monkeypatch.setattr(service, "_load_mart", lambda path: fake_mart())
    result = service.answer_question("Which states are most late?")
    assert result["evidence"]["states"][0]["customer_state"] == "SP"
    assert result["evidence"]["states"][0]["late_deliveries"] == 2


def test_sales(monkeypatch):
    monkeypatch.setattr(service, "_load_mart", lambda path: fake_mart())
    result = service.answer_question("Monthly sales value")
    assert result["evidence"]["months"][0]["item_value_brl"] == 30.0


def test_reviews(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "_load_mart", lambda path: fake_mart())
    pd.DataFrame({"order_id": ["a", "b", "c", "a"],
                  "review_score": [1, 5, 2, 5]}).to_csv(
        tmp_path / "olist_order_reviews_dataset.csv", index=False
    )
    result = service.answer_question("Customer review ratings", raw_dir=tmp_path)
    groups = {x["delivery_group"]: x for x in result["evidence"]["delivery_groups"]}
    assert groups["late"]["reviewed_orders"] == 2
    assert groups["late"]["low_reviews"] == 1


def test_llm_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "_qwen_paraphrase", lambda *args: (args[-1], "fallback"))
    result = service.answer_question("Pending cases?", db_path=tmp_path / "db.sqlite3", use_llm=True)
    assert result["answer_mode"] == "fallback"
