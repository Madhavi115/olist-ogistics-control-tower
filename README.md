# Olist Logistics AI Control Tower

**An end-to-end logistics analytics, machine-learning and agentic AI prototype** built with Python, scikit-learn, FastAPI, LangGraph, locally hosted Qwen3, SQLite, Streamlit and Docker.

The project uses the public Olist Brazilian e-commerce dataset to explore a practical question: **which shipments deserve investigation, what evidence supports that decision, and how should a human reviewer act on the findings?**

> **Status:** Working **local research/demo prototype**, not a live logistics product. Models use historical records, risk scores are **not calibrated probabilities**, and the AI assistant does not access live carrier data or autonomously approve operational actions. The Docker configuration is intended for local use, not public internet deployment.

## At a glance

| Area | Implemented capability |
| --- | --- |
| Data engineering | Validated and transformed **99,441 historical orders** into analysis-ready datasets |
| Business analytics | Delivery performance, seller and regional patterns, revenue and customer-review exploration |
| Delay-risk model | Random Forest V3; **ROC-AUC 0.738** on a chronological holdout |
| Investigation prioritization | Top-10% review budget identified **179 late orders in 1,930 flagged** (**~2.65× lift**) |
| Customer-review risk | Exploratory 1–2-star review risk model; **ROC-AUC ~0.587** on its historical test cohort |
| Agentic AI | LangGraph-based investigations and evidence-backed, read-only business Q&A with optional local Qwen3 |
| Human review | SQLite-backed investigation cases, review decisions and operations queue |
| Delivery & operations | Docker Compose, service health/readiness endpoints, structured request logs and in-memory API metrics |

## What the application does

1. **Explore historical performance.** Business analytics pages summarize delivery timeliness, regional logistics, seller patterns and customer reviews.
2. **Rank shipment risk.** FastAPI scores one order or a batch, and flags the highest-ranked subset for investigation.
3. **Investigate with verified evidence.** A LangGraph workflow produces deterministic findings and can request a structured explanation from locally running Qwen3; the AI output remains separate from verified findings.
4. **Review cases with a human in the loop.** Investigations can become SQLite-backed cases for operations review, without modifying external carrier systems.
5. **Ask historical business questions.** The read-only Business Assistant routes questions to relevant historical analytics or case information and returns source-grounded summaries.
6. **Monitor the local service.** A Streamlit monitoring page displays API liveness, model readiness, request counts, server errors and timing statistics.

## Architecture

```mermaid
flowchart LR
    A[Olist historical CSVs] --> B[Validation and Pandas feature engineering]
    B --> C[Historical analytics and reports]
    B --> D[scikit-learn model training]
    D --> E[(Local model artifacts)]

    U[Streamlit dashboard] --> F[FastAPI]
    F --> G[Batch prediction / investigation]
    G --> E
    G --> H[LangGraph evidence workflow]
    H --> I[Verified findings]
    H -. optional .-> J[Local Ollama / Qwen3]
    J --> K[AI-generated assessment]
    I --> L[Human review workflow]
    K --> L
    L --> M[(SQLite case store)]

    F --> N[Read-only business assistant]
    N --> C
    N --> M
    N -. optional phrasing .-> J

    F --> O[Request logging / metrics]
    U --> P[Service Monitoring page]
    P --> O
```

The **Streamlit dashboard** and **FastAPI backend** run as separate Docker Compose services. Container-to-container calls use `http://api:8000`; from a browser on the host Mac, use `http://127.0.0.1:8000`.

For data flow, monitoring boundaries and design trade-offs, see [Architecture and design notes](docs/ARCHITECTURE.md).

## Model evaluation

### Delivery-delay model (Random Forest V3)

The retrospective experiment used a **chronological 60% / 20% / 20%** train/validation/test split. The held-out test period included **19,294 orders**, with **674 late deliveries** (~3.49% prevalence).

| Test metric | Logistic regression | Random Forest V3 |
| --- | ---: | ---: |
| ROC-AUC | 0.6950 | **0.7380** |
| Average precision | 0.0700 | **0.0778** |
| Precision at top 10% | 6.74% | **9.27%** |
| Late deliveries identified in top 1,930 | 130 | **179** |
| Lift vs. test-period prevalence | 1.93× | **~2.65×** |

The validation late-delivery rate (~9.93%) was substantially higher than in the held-out test period (~3.49%), highlighting temporal distribution shift. Scores rank orders; they should **not** be presented as reliable absolute probabilities, causal results or realized operational savings.

### Customer-review risk

A separate exploratory model predicts risk of a **1–2-star review** using the eligible reviewed-order cohort. The baseline Random Forest achieved **ROC-AUC ~0.587**, **average precision ~0.175**, and **~2.24× lift** for the highest-scored 10% on its historical test set. This cohort excludes orders without eligible review outcomes, so selection bias and changing review behavior limit interpretation.

## Technology

**Data & ML:** Python 3.11+, Pandas, NumPy, scikit-learn, joblib, SQLite  
**AI orchestration:** LangGraph, LangChain Ollama, Qwen3 (optional, local)  
**Backend & UI:** FastAPI, Pydantic, Uvicorn, Streamlit, Plotly  
**Engineering:** Docker Compose, pytest, Ruff, GitHub Actions, JSON request logs, health checks

## Quick start with Docker (local use)

**Prerequisites:** Docker Desktop / Docker Compose and a locally available model artifact. This repository does **not** include the full raw Olist dataset or trained `.joblib` files.

```bash
# Clone the existing GitHub repository
 git clone https://github.com/Madhavi115/olist-ogistics-control-tower.git
 cd olist-ogistics-control-tower

# Add required data and trained artifacts (see below), then:
docker compose up -d --build
docker compose ps
```

The API expects the trained model at `artifacts/delay_model_v3.joblib`; if it is missing, train the model locally before expecting `/health` to pass. Local containers are published only on the host loopback interface.

| Local service | Address |
| --- | --- |
| Streamlit dashboard | http://127.0.0.1:8501 |
| FastAPI interactive API docs | http://127.0.0.1:8000/docs |
| Model readiness | http://127.0.0.1:8000/health |
| Process liveness | http://127.0.0.1:8000/live |
| Development metrics | http://127.0.0.1:8000/monitoring/metrics |

```bash
# Check services (if local Python environment is installed)
python scripts/check_services.py

# Inspect logs and stop
 docker compose logs --tail=100 api
 docker compose logs --tail=100 dashboard
 docker compose stop
```

**Important configuration:** The backend service is named `api` on the Docker network. Dashboard pages must resolve the backend to `http://api:8000` when running inside Docker; use the relevant `API_BASE_URL` / `OLIST_API_URL` environment configuration in `compose.yaml`. Do not use container-local `127.0.0.1` for inter-service calls. Optional host Ollama access requires separate Docker-to-host networking configuration.

## Run from Python without Docker

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Download the upstream [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), and place at least the following files in `data/raw/`:

```text
data/raw/olist_orders_dataset.csv
data/raw/olist_order_items_dataset.csv
data/raw/olist_customers_dataset.csv
```

Generate pipeline outputs and train the historical delay-risk model:

```bash
python -m olist_logistics
python -m olist_logistics.ml_v3
```

Run the services in **two separate terminals** from the repository root:

```bash
# Terminal 1
python -m uvicorn olist_logistics.api:app --reload

# Terminal 2
python -m streamlit run dashboard/app.py
```

Optional local AI generation:

```bash
ollama pull qwen3:4b
ollama list
```

Keep Ollama running if you want Qwen3-based narratives. The application can provide deterministic evidence or fallback explanations if AI generation is unavailable, depending on the workflow.

## Main API routes

| Method | Route | Description |
| --- | --- | --- |
| GET | `/health` | Readiness: trained model can be loaded |
| GET | `/live` | Process liveness |
| POST | `/predict` | Single-order delay-risk score |
| POST | `/predict/batch` | Ranked batch with review-budget flags |
| POST | `/investigate` | Evidence-grounded investigation workflow |
| POST | `/assistant/ask` | Read-only historical business assistant |
| GET | `/cases` and `/cases/summary` | Investigation case queue and counts |
| POST | `/cases/from-investigation` | Persist an investigation case |
| POST | `/cases/{case_id}/review` | Record a human review decision |
| GET | `/monitoring/metrics` | Process-local request counters and timings |

Check `/docs` for the current request/response schemas and any additional endpoints.

## Automated checks

```bash
python -m ruff check .
python -m pytest -q
```

Tests exercise data transformations, risk scoring, assistant workflows, case persistence and monitoring. Some end-to-end demonstrations require locally generated data/model artifacts and running services. CI should not require a live Qwen3 server.

## Repository map

```text
src/olist_logistics/    Data pipeline, model training, FastAPI, LangGraph, cases, assistant, monitoring
dashboard/app.py        Main Streamlit application
dashboard/pages/        Business Assistant, Operations Review, model comparison, Service Monitoring
scripts/                Local setup, evaluation, monitoring and demo helpers
tests/                  Automated unit and API tests
docs/                   Architecture and supporting documentation
compose.yaml            Local two-service Docker Compose deployment
Dockerfile              Container image definition
artifacts/              Local trained model and case database (not versioned)
data/raw/               Upstream Olist CSVs (not versioned)
```

## Screenshots and demonstration

Add **real screenshots from your running application** in `docs/screenshots/` and link them here, ideally showing the shipment leaderboard, Operations Review, Business Assistant and Service Monitoring. Do not include private files, personal information or generated visuals labeled as actual application screenshots.

A straightforward demo: load the five sample shipments, inspect the risk leaderboard and verified evidence, create/review a case, ask a historical question, then inspect monitoring metrics.

## Boundaries and future work

- **No live carrier integration:** no current shipment scans, external dispatch actions or measured intervention benefits.
- **No calibration guarantee:** ranked scores are not validated absolute event probabilities.
- **Evaluation limitations:** retrospective cohorts and temporal distribution shift, including review-outcome selection bias.
- **LLM caution:** local Qwen3 responses may be incorrect; verified data and generated interpretations remain distinguishable.
- **Monitoring limitations:** process-local in-memory counters reset on restart; not long-term drift detection or a persistent observability platform.
- **Security limitations:** local demo without production-grade authentication, authorization, privacy controls or secured public deployment. Do not expose the case-review or monitoring endpoints to the public internet.

Possible extensions include probability calibration, rolling-origin evaluation, longitudinal drift monitoring, stronger access control and live operational integrations.

## Data attribution and licensing

Dataset: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Download and use it under the dataset provider's terms. Original raw files are not included in this repository. Add a dedicated source-code `LICENSE` file before describing the software as open-source under a particular license.
