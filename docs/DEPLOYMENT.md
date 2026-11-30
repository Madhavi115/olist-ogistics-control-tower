# Deployment Guide

## Olist Logistics AI Control Tower

This guide describes how to run the application locally using Docker Compose.

## Prerequisites

- Docker Desktop
- Docker Compose
- Git
- Trained ML model artifacts in the `artifacts/` directory

## Start the Application

From the repository root:

```bash
docker compose build
docker compose up -d
docker compose ps
```

Both services should start and report healthy after initialization.

## Application URLs

| Service               | Local URL                                |
| --------------------- | ---------------------------------------- |
| Streamlit Dashboard   | http://127.0.0.1:8501                    |
| FastAPI Documentation | http://127.0.0.1:8000/docs               |
| API Liveness          | http://127.0.0.1:8000/live               |
| Model Readiness       | http://127.0.0.1:8000/health             |
| API Metrics           | http://127.0.0.1:8000/monitoring/metrics |

## Container Networking

Docker Compose runs FastAPI and Streamlit as separate services.

Inside the Docker network, the dashboard connects to the API using:

`http://api:8000`

Configure the dashboard service with:

```yaml
environment:
  API_BASE_URL: http://api:8000
```

For browser access from the host MacBook, use `http://127.0.0.1:8000`.

## Monitoring

Open the **Service Monitoring** page in Streamlit to inspect:

- API process liveness
- ML model readiness
- Request counts
- HTTP server errors
- API request durations

Metrics are stored in memory and reset when the API process restarts.

## Troubleshooting

View application logs:

```bash
docker compose logs --tail=100 api
docker compose logs --tail=100 dashboard
```

Check container status:

```bash
docker compose ps
```

If ports `8000` or `8501` are already occupied, stop the other local development servers before restarting Docker.

## Stop the Application

```bash
docker compose stop
```

Restart:

```bash
docker compose up -d
```

## Security and Limitations

This configuration is intended for local development and portfolio demonstrations.

- API authentication is not implemented.
- Monitoring metrics are not persistent.
- Ollama/Qwen3 connectivity may require additional host-to-container configuration.
- Do not expose the services publicly without appropriate security controls.
