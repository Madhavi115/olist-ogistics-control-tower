"""Case endpoint tests without requiring live scoring or Ollama."""

from fastapi.testclient import TestClient

from olist_logistics import api, case_routes
from olist_logistics.case_store import create_priority_cases


def test_case_endpoints(monkeypatch, tmp_path):
    db = tmp_path / "api_cases.db"
    from test_case_store import example_investigation

    monkeypatch.setattr(case_routes, "list_cases", lambda status=None: __import__(
        "olist_logistics.case_store", fromlist=["list_cases"]
    ).list_cases(status, db))
    monkeypatch.setattr(case_routes, "get_case", lambda case_id: __import__(
        "olist_logistics.case_store", fromlist=["get_case"]
    ).get_case(case_id, db))
    monkeypatch.setattr(case_routes, "review_case", lambda cid, decision, reviewer, notes: __import__(
        "olist_logistics.case_store", fromlist=["review_case"]
    ).review_case(cid, decision, reviewer, notes, db))

    case = create_priority_cases(example_investigation(), db)[0]
    client = TestClient(api.app)
    assert client.get("/cases").status_code == 200
    assert len(client.get("/cases").json()["cases"]) == 1
    assert client.get(f"/cases/{case['id']}").status_code == 200
    assert client.get("/cases/missing").status_code == 404
    assert client.get("/cases?status=invalid").status_code == 422
    resp = client.post(f"/cases/{case['id']}/review", json={
        "decision": "approved", "reviewer": "analyst", "notes": "Reviewed evidence",
    })
    assert resp.status_code == 200
    assert resp.json()["history"][0]["decision"] == "approved"
    assert client.post(f"/cases/{case['id']}/review", json={
        "decision": "rejected", "reviewer": "analyst", "notes": "Cannot change",
    }).status_code == 409


def test_case_creation_does_not_trust_client_scores(monkeypatch, tmp_path):
    db = tmp_path / "verified_cases.db"
    from test_case_store import example_investigation

    seen = []
    def fake_investigate(payload):
        seen.append(payload)
        from types import SimpleNamespace
        return SimpleNamespace(model_dump=lambda mode: example_investigation())

    monkeypatch.setattr(api, "investigate", fake_investigate)
    from olist_logistics.case_store import create_priority_cases as store_create
    monkeypatch.setattr(case_routes, "create_priority_cases", lambda data: store_create(data, db))
    client = TestClient(api.app)
    payload = {"orders": [{
        "order_id": "ORDER-004", "purchase_timestamp": "2018-03-04T11:00:00",
        "estimated_delivery_date": "2018-03-12T00:00:00", "item_count": 3,
        "total_price": 300, "total_freight": 45, "customer_state": "BA",
    }], "top_fraction": 1.0}
    result = client.post("/cases/from-investigation", json=payload)
    assert result.status_code == 201
    assert len(seen) == 1
    assert result.json()["cases"][0]["order_id"] == "ORDER-004"
    assert client.post("/cases/from-investigation", json={"ranking": {"score": 1}}).status_code == 422
