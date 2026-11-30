# Local-only research prototype; not a hardened public deployment.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN python -m pip install --upgrade pip && python -m pip install .
COPY dashboard/ ./dashboard/
COPY data/sample_orders.csv ./data/sample_orders.csv
EXPOSE 8000 8501
