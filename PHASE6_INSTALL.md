# Phase 6 — Local container deployment and basic monitoring

This package targets **local Docker Compose demonstration**, not internet-facing production. The API includes case-review write endpoints without authentication. **Do not expose it publicly.** All Compose ports are bound to `127.0.0.1` on your Mac.

## Install

Copy `Dockerfile`, `compose.yaml`, `.dockerignore`, `scripts/` and `tests/test_deployment_config.py` into the repository root, maintaining their paths. Do not remove any existing files or your `artifacts` directory. Docker Desktop (with Compose) must be installed and running.

`compose.yaml` assumes you have already trained `artifacts/delay_model_v3.joblib` locally and have `data/sample_orders.csv`. For business analytics, the original Olist CSVs should be in `data/raw/`. The dashboard will use existing `reports/` files, if available.

**Before starting containers**, configure the dashboard's server-to-server API URL. Existing pages default to `127.0.0.1:8000`, which points to the Streamlit container itself, not the API container. This guarded helper only changes the three known Streamlit pages, and is safe to rerun:

```bash
python scripts/configure_dashboard_urls.py --check
python scripts/configure_dashboard_urls.py
git diff -- dashboard/app.py dashboard/pages/Operations_Review.py dashboard/pages/Business_Assistant.py
```

If the helper reports a missing/changed file, stop and inspect your local pages rather than forcing edits. When running outside Docker the default still points to `http://127.0.0.1:8000`.

Create local directories if absent and keep existing content:

```bash
mkdir -p artifacts data/raw reports
ls -l artifacts/delay_model_v3.joblib
```

If the model doesn't exist, retrain it with your existing `python -m olist_logistics.ml_v3` workflow before proceeding. **Do not copy raw data or models into the Docker image.**

## Run

```bash
docker compose build
docker compose up -d
docker compose ps
docker compose logs --tail=80 api
docker compose logs --tail=80 dashboard
python scripts/check_services.py
```

Visit http://127.0.0.1:8501 (dashboard) and http://127.0.0.1:8000/docs (API). Dashboard pages default internally to `http://api:8000` when containerized, but the URLs shown in the browser remain local.

After an API container restart, case records persist because `./artifacts` is mounted into `/app/artifacts`. `data/raw` and `reports` are mounted read-only. Docker Compose keeps the dashboard and API on a private internal service network.

## Important Ollama limitation

Your existing `investigation_agent_llm.py` has historically used `http://127.0.0.1:11434`, hardcoded. **Inside the API container this points to the container, not Ollama on your Mac.** Thus Docker mode may use deterministic fallback until you explicitly configure the LLM client to connect to a reachable Ollama host, for example `host.docker.internal:11434`, with appropriate Ollama binding/security settings. Do not publicly expose Ollama. Do not assume Qwen3 works in Docker until you test it. This package deliberately leaves your working LLM module untouched.

## Monitoring and diagnostics

- API `/health` confirms that the saved delivery model can load.
- Streamlit `/_stcore/health` confirms the dashboard process is responding.
- `python scripts/check_services.py` returns nonzero exit status if either service is unhealthy.
- `docker compose ps`, `docker compose logs -f --tail=100 api`, and `docker stats` provide health, log, and resource visibility.
- Health probes do **not** prove correct ML predictions, working Ollama, or successful database writes. Perform a manual workflow test for those.

Stop without deleting data:

```bash
docker compose down
```

Do **not** use `docker compose down -v` to clean up data, and do not delete `artifacts/`—it contains your trained models and SQLite case history.

## Verification

```bash
python -m ruff check .
python -m pytest -q
python -m pytest tests/test_deployment_config.py -q
```

Be aware that the Docker build requires working dependency resolution against your current `pyproject.toml`. The existing repository is not available in this package, so container integration must be tested on your Mac. This is a **local demo foundation**, not completed production deployment.

## Before any future public deployment

Add proper authentication and authorization on all case-review/write endpoints, session management, CSRF and input protections as applicable, secrets management, transport encryption, a secure persistent data store, rate limiting, privacy review, model monitoring and retention policy, and a production-grade Ollama serving strategy. Do not rely on the current rule-based read-only assistant filter as an authorization control.
