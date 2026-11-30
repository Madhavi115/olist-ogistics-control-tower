"""SQLite case-review tests: no external model, Ollama or internet required."""

import pytest

from olist_logistics.case_store import (
    CaseNotFoundError,
    InvalidDecisionError,
    create_priority_cases,
    get_case,
    list_cases,
    review_case,
)


def example_investigation():
    return {
        "ranking": {
            "model": "random_forest_v3",
            "ranked_shipments": [
                {"order_id": "ORDER-004", "delay_risk_score": 0.6039,
                 "priority_investigation": True},
                {"order_id": "ORDER-001", "delay_risk_score": 0.2,
                 "priority_investigation": False},
            ],
        },
        "verified_findings": [{"order_id": "ORDER-004", "known": "purchase info"}],
        "ai_analysis": {"assessment": "Unverified, batch-level analysis"},
        "ai_status": "ok",
    }


def test_create_priority_only_and_retrieve(tmp_path):
    path = tmp_path / "cases.db"
    result = create_priority_cases(example_investigation(), path)
    assert len(result) == 1
    assert result[0]["order_id"] == "ORDER-004"
    assert result[0]["status"] == "pending"
    assert result[0]["verified_findings"]["known"] == "purchase info"
    assert result[0]["ai_context"]["assessment"].startswith("Unverified")
    assert len(list_cases(db_path=path)) == 1


def test_idempotent_and_preserves_review(tmp_path):
    path = tmp_path / "cases.db"
    case = create_priority_cases(example_investigation(), path)[0]
    review_case(case["id"], "approved", "analyst", "Checked available order evidence", path)
    repeat = create_priority_cases(example_investigation(), path)
    assert repeat[0]["id"] == case["id"]
    assert repeat[0]["status"] == "approved"
    assert len(repeat[0]["history"]) == 1


def test_review_audit_log_persists(tmp_path):
    path = tmp_path / "cases.db"
    case = create_priority_cases(example_investigation(), path)[0]
    review_case(case["id"], "needs_information", "alice", "Need carrier details", path)
    final = review_case(case["id"], "rejected", "bob", "No actionable evidence", path)
    assert final["status"] == "rejected"
    assert [e["decision"] for e in final["history"]] == ["needs_information", "rejected"]
    assert get_case(case["id"], path)["history"][1]["reviewer"] == "bob"


def test_final_is_immutable(tmp_path):
    path = tmp_path / "cases.db"
    case = create_priority_cases(example_investigation(), path)[0]
    review_case(case["id"], "approved", "analyst", "Good reason", path)
    with pytest.raises(InvalidDecisionError):
        review_case(case["id"], "rejected", "analyst", "Change my mind", path)


def test_missing_and_invalid_inputs(tmp_path):
    path = tmp_path / "cases.db"
    with pytest.raises(CaseNotFoundError):
        get_case("missing", path)
    case = create_priority_cases(example_investigation(), path)[0]
    with pytest.raises(InvalidDecisionError):
        review_case(case["id"], "approved", "", "reason", path)
    with pytest.raises(InvalidDecisionError):
        review_case(case["id"], "unknown", "alice", "reason", path)
    with pytest.raises(ValueError):
        list_cases(status="nonsense", db_path=path)


def test_ai_unavailable_still_creates_case(tmp_path):
    data = example_investigation()
    data["ai_analysis"] = None
    data["ai_status"] = "unavailable"
    result = create_priority_cases(data, tmp_path / "cases.db")
    assert result[0]["ai_context"] is None
    assert result[0]["ai_status"] == "unavailable"
