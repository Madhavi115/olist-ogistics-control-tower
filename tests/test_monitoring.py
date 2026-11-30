"""Monitoring safety and API tests independent of model, SQLite or Ollama."""

import json
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient

from olist_logistics.monitoring import JsonFormatter, MetricStore, install_monitoring


def make_app():
    app = FastAPI()

    @app.get("/cases/{case_id}")
    def get_case(case_id: str):
        return {"id": case_id}

    @app.get("/broken")
    def broken():
        raise RuntimeError("Intentional test failure")

    install_monitoring(app)
    return app


def test_liveness_and_request_id():
    with TestClient(make_app()) as client:
        response = client.get("/live")
        assert response.status_code == 200
        assert response.json() == {"status": "alive"}
        assert response.headers["X-Request-ID"]


def test_metrics_include_template_not_case_identifier():
    with TestClient(make_app()) as client:
        client.get("/cases/secret-case-123?token=private")
        result = client.get("/monitoring/metrics")
        assert result.status_code == 200
        rows = result.json()["routes"]
        assert any(row["route"] == "/cases/{case_id}" for row in rows)
        assert "secret-case-123" not in json.dumps(result.json())
        assert "private" not in json.dumps(result.json())


def test_metrics_endpoint_does_not_count_itself():
    with TestClient(make_app()) as client:
        first = client.get("/monitoring/metrics").json()
        second = client.get("/monitoring/metrics").json()
        assert first["total_requests"] == second["total_requests"] == 0


def test_server_exception_recorded_as_500():
    with TestClient(make_app(), raise_server_exceptions=False) as client:
        response = client.get("/broken")
        assert response.status_code == 500
        metrics = client.get("/monitoring/metrics").json()
        assert metrics["server_errors"] == 1
        assert any(row["route"] == "/broken" and row["status"] == 500 for row in metrics["routes"])


def test_metric_store_counters_and_average():
    store = MetricStore()
    store.record("GET", "/test", 200, 10.0)
    store.record("GET", "/test", 200, 20.0)
    row = store.snapshot()["routes"][0]
    assert row["requests"] == 2
    assert row["mean_duration_ms"] == 15.0
    assert row["max_duration_ms"] == 20.0


def test_log_formatter_does_not_emit_request_payload():
    record = logging.LogRecord("test", logging.INFO, "", 1, "http_request", (), None)
    record.method = "GET"
    record.route = "/cases/{case_id}"
    record.status = 200
    record.duration_ms = 3.2
    record.request_id = "abc"
    output = json.loads(JsonFormatter().format(record))
    assert output["route"] == "/cases/{case_id}"
    assert "body" not in output
    assert "client_ip" not in output
    assert output["duration_ms"] == 3.2
