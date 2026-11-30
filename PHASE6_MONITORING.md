# Phase 6 — Local monitoring update

This update is additive to your existing project. It includes a current `src/olist_logistics/api.py` with monitoring installed. **Back up and compare your local `api.py` before replacing it**, particularly if you have made changes since the uploaded version.

## Files

- `src/olist_logistics/api.py` — current uploaded API with two-line monitoring integration
- `src/olist_logistics/monitoring.py` — JSON request logs, liveness endpoint and in-memory counters
- `dashboard/pages/Service_Monitoring.py` — basic local monitoring page
- `tests/test_monitoring.py` — six focused tests

## Install

Copy the file structure into the project root (not into a nested directory). Do not copy or delete any database or model artifacts.

```bash
python -m ruff check .
python -m pytest -q
```

If the original API differs from the included `api.py`, add only the following lines **at the end** of your existing `api.py` instead of overwriting it:

```python
from .monitoring import install_monitoring  # noqa: E402

install_monitoring(app)
```

## Run with Docker

```bash
docker compose up -d --build
docker compose ps
python scripts/check_services.py
```

Then use http://127.0.0.1:8501 and open **Service Monitoring** in the Streamlit sidebar.

The API exposes:

- `GET /live` — application process is responsive; does not load a model
- `GET /health` — existing model-readiness check (unchanged)
- `GET /monitoring/metrics` — process-local counts and mean/max request duration grouped by HTTP method, *route template*, and status

Example checks:

```bash
curl -s http://127.0.0.1:8000/live
curl -s http://127.0.0.1:8000/monitoring/metrics
```

## Limitations and security

This is **local-only demo monitoring**. The metrics endpoint has no authentication; keep FastAPI bound to `127.0.0.1` in Docker Compose and do not expose it on a public host. Logs contain only timestamps, HTTP method, route template, response status, duration, and random request IDs, not payloads, query strings, case IDs, or client IPs. Metrics are in memory and reset on restart; they do not represent ML feature drift, model accuracy over time, centralized tracing, or historical long-term health. The monitoring page uses `API_BASE_URL` when provided; ensure your Compose dashboard has that variable pointing to `http://api:8000`.

Run the full test suite and verify your existing predictions, case queue, and assistant still work after rebuilding containers. Stage these new source/config files in a feature branch when ready; avoid committing any raw Olist data, local database, or model artifacts.
