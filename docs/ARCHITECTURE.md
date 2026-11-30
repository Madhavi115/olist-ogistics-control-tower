# System architecture and engineering decisions

## High-level component diagram

```mermaid
flowchart TB
  subgraph Offline[Offline historical pipeline]
    Raw[Olist CSVs] --> Clean[Validation and Pandas transformations]
    Clean --> Analytics[Business analytics and reports]
    Clean --> Train[Chronological model training]
    Train --> Model[(Random Forest model artifact)]
  end

  subgraph Docker[Docker Compose - local development]
    UI[Streamlit UI and pages] -->|HTTP via api:8000| API[FastAPI]
    API --> Pred[Prediction endpoints]
    Pred --> Model
    API --> Investigate[LangGraph investigation]
    Investigate --> Evidence[Deterministic verified findings]
    Investigate -. optional .-> LLM[Qwen3 via Ollama]
    API --> Assistant[Read-only business assistant]
    Assistant --> Analytics
    Assistant --> Cases[(SQLite investigation cases)]
    API --> Review[Human review endpoints]
    Review --> Cases
    Evidence --> Review
    API --> Telemetry[Request logs, liveness, metrics]
    UI --> Monitoring[Service Monitoring UI]
    Monitoring --> Telemetry
  end
```

> The optional Ollama instance may be hosted outside Docker. It requires explicitly configured networking from containers; the diagram does not imply it is bundled with Compose.

## Design decisions

| Decision | Why | Trade-off |
| --- | --- | --- |
| Chronological evaluation | Reduces unrealistic future-to-past information leakage | Distribution shift causes unstable rates across periods |
| Top-fraction ranking | Maps model scores to a fixed investigation budget | Ranking is not a calibrated probability or operational impact estimate |
| Verified findings separate from Qwen3 text | Makes deterministic evidence auditable | AI wording still needs review |
| LangGraph orchestration | Explicit investigation and assistant steps | Additional workflow complexity compared with simple API handlers |
| SQLite local case store | Easy local persistence and human review demo | Not a multi-user, production-grade operational database |
| Separate API / Streamlit containers | Reproducible service boundaries | Requires explicit inter-container API URL configuration |
| Structured logs and in-memory metrics | Simple debugging and observability with low setup | Not durable metrics, tracing or drift detection |

## Core pathways

**Shipment investigation:** Streamlit submits a batch to FastAPI. The service validates features, ranks shipment risk with the saved model, obtains deterministic evidence, optionally requests a Qwen3 assessment, and returns both verified findings and generated commentary. Reviewers can create local cases and record decisions in SQLite.

**Business Assistant:** A read-only LangGraph workflow selects sources such as historical regional analytics, review aggregates or existing cases. It constructs evidence-backed answers; Qwen3 phrasing is optional. This assistant does not write to external logistics systems.

**Monitoring:** FastAPI emits request logs and tracks HTTP method, route pattern, status, counts and timings. `/live` represents application responsiveness; `/health` checks model readiness. The dashboard fetches metrics using the Compose service hostname `api`.

## Local environment and data boundaries

- Host browser: `http://127.0.0.1:8501` for Streamlit and `http://127.0.0.1:8000` for FastAPI.
- Inside the dashboard container: `http://api:8000` for the API, supplied through Docker Compose environment configuration.
- Local model artifacts: mounted from `./artifacts`; original raw dataset: mounted read-only from `./data/raw`.
- No public internet-facing auth, carrier API integration or long-lived metrics backend has been implemented.

## Evaluation interpretation

Delivery delay: retrospective test ROC-AUC **0.738**, average precision **0.0778**, and **179 late orders among 1,930 top-ranked alerts**. This is classification/ranking performance on a specific historical period, not proof of prevented delays.

Customer reviews: exploratory test ROC-AUC **~0.587**, average precision **~0.175** on reviewed-order cohort. The labels and cohort introduce selection effects; do not compare this score as if it were the same task as delay prediction.
