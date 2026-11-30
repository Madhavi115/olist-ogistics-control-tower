"""Local Docker / FastAPI monitoring view (not a public metrics console)."""

from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Service Monitoring | Olist", page_icon="📟", layout="wide")
st.title("Service monitoring")
st.caption("Local development diagnostics · process-local metrics, reset on restart")
api_url = st.text_input(
    "API base URL",
    value=os.getenv("API_BASE_URL", "http://api:8000"),
).rstrip("/")

if st.button("Refresh metrics", type="primary") or "monitoring_data" not in st.session_state:
    try:
        live = requests.get(f"{api_url}/live", timeout=5)
        ready = requests.get(f"{api_url}/health", timeout=10)
        metrics = requests.get(f"{api_url}/monitoring/metrics", timeout=5)
        metrics.raise_for_status()
        st.session_state["monitoring_data"] = {
            "live": live.status_code == 200,
            "ready": ready.status_code == 200,
            "metrics": metrics.json(),
        }
    except (requests.RequestException, ValueError) as exc:
        st.error(f"Monitoring unavailable: {exc}")
        st.stop()

data = st.session_state["monitoring_data"]
metrics = data["metrics"]
a, b, c, d = st.columns(4)
a.metric("API process", "Live" if data["live"] else "Unavailable")
b.metric("Model readiness", "Ready" if data["ready"] else "Not ready")
c.metric("Requests recorded", metrics["total_requests"])
d.metric("Server errors (5xx)", metrics["server_errors"])
st.caption(f"Monitoring started: {metrics['started_at_utc']}")
st.info("The dashboard shows in-memory API counters, not long-term monitoring or prediction-quality drift.")
rows = metrics.get("routes", [])
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
else:
    st.info("No API requests have been recorded yet.")
