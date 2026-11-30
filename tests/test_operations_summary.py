"""Operations queue summary and historical persistence tests."""

from fastapi.testclient import TestClient
from test_case_store import example_investigation

from olist_logistics import api, case_routes
from olist_logistics.case_store import case_summary, create_priority_cases, review_case


def test_empty_summary(tmp_path):
    assert case_summary(tmp_path / "cases.db") == {
        "total": 0, "pending": 0, "needs_information": 0, "approved": 0, "rejected": 0,
    }


def test_summary_counts_all_statuses_and_persists(tmp_path):
    db = tmp_path / "cases.db"
    first = example_investigation()
    case1 = create_priority_cases(first, db)[0]
    review_case(case1["id"], "approved", "alice", "Enough evidence", db)
    second = example_investigation()
    second["ranking"]["ranked_shipments"][0]["order_id"] = "ORDER-002"
    second["verified_findings"][0]["order_id"] = "ORDER-002"
    case2 = create_priority_cases(second, db)[0]
    review_case(case2["id"], "needs_information", "bob", "Need carrier evidence", db)
    third = example_investigation()
    third["ranking"]["ranked_shipments"][0]["order_id"] = "ORDER-003"
    third["verified_findings"][0]["order_id"] = "ORDER-003"
    create_priority_cases(third, db)
    expected = {"total": 3, "pending": 1, "needs_information": 1, "approved": 1, "rejected": 0}
    assert case_summary(db) == expected
    assert case_summary(db) == expected


def test_summary_api(monkeypatch, tmp_path):
    db = tmp_path / "cases.db"
    monkeypatch.setattr(case_routes, "case_summary", lambda: case_summary(db))
    client = TestClient(api.app)
    response = client.get("/cases/summary")
    assert response.status_code == 200
    assert response.json()["total"] == 0
