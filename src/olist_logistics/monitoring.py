"""Local-only API monitoring: bounded route metrics and privacy-conscious JSON logs.

No request bodies, query strings, client addresses, reviewer IDs, or order IDs
are logged. Metrics are process-local and reset on API restart.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, Request


class JsonFormatter(logging.Formatter):
    """Format known structured fields without serializing request data."""

    def format(self, record: logging.LogRecord) -> str:
        fields = {
            "timestamp_utc": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        for name in ("method", "route", "status", "duration_ms", "request_id"):
            if hasattr(record, name):
                fields[name] = getattr(record, name)
        return json.dumps(fields, separators=(",", ":"))


class MetricStore:
    """Minimal request counters; lock protects concurrent updates."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._counts: dict[tuple[str, str, int], int] = defaultdict(int)
        self._duration_sum: dict[tuple[str, str, int], float] = defaultdict(float)
        self._duration_max: dict[tuple[str, str, int], float] = defaultdict(float)

    def record(self, method: str, route: str, status: int, duration_ms: float) -> None:
        key = (method, route, status)
        with self._lock:
            self._counts[key] += 1
            self._duration_sum[key] += duration_ms
            self._duration_max[key] = max(self._duration_max[key], duration_ms)

    def snapshot(self) -> dict:
        with self._lock:
            rows = [
                {
                    "method": method,
                    "route": route,
                    "status": status,
                    "requests": count,
                    "errors": count if status >= 500 else 0,
                    "mean_duration_ms": round(self._duration_sum[(method, route, status)] / count, 2),
                    "max_duration_ms": round(self._duration_max[(method, route, status)], 2),
                }
                for (method, route, status), count in self._counts.items()
            ]
        rows.sort(key=lambda row: (row["route"], row["method"], row["status"]))
        return {
            "started_at_utc": self.started_at,
            "total_requests": sum(row["requests"] for row in rows),
            "server_errors": sum(row["errors"] for row in rows),
            "routes": rows,
            "note": "In-memory metrics, reset when the API restarts; not a production observability system.",
        }


def install_monitoring(app: FastAPI) -> MetricStore:
    """Add liveness, local diagnostics and middleware once to an existing app."""
    store = MetricStore()
    logger = logging.getLogger("olist.request")
    logger.setLevel(os.getenv("OLIST_LOG_LEVEL", "INFO").upper())
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.propagate = False

    @app.get("/live", tags=["Operations"])
    def live() -> dict:
        """Process liveness only; /health remains model-readiness check."""
        return {"status": "alive"}

    @app.get("/monitoring/metrics", tags=["Operations"])
    def metrics() -> dict:
        """Local demo metrics; do not expose this endpoint on a public network."""
        return store.snapshot()

    @app.middleware("http")
    async def monitor_requests(request: Request, call_next):
        start = time.perf_counter()
        request_id = str(uuid4())
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            duration_ms = (time.perf_counter() - start) * 1000
            route_obj = request.scope.get("route")
            # Never include raw URL paths: /cases/{id} would expose case IDs.
            route = getattr(route_obj, "path", None) or "unmatched"
            if route != "/monitoring/metrics":
                store.record(request.method, route, status, duration_ms)
                logger.info(
                    "http_request",
                    extra={
                        "method": request.method,
                        "route": route,
                        "status": status,
                        "duration_ms": round(duration_ms, 2),
                        "request_id": request_id,
                    },
                )

    return store
