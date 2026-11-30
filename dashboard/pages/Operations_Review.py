"""Human review queue for investigation cases. Run via Streamlit's pages menu."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from dashboard.dashboard_core import DashboardError, orders_from_csv

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "data" / "sample_orders.csv"

st.set_page_config(page_title="Operations Review | Olist", page_icon="📋", layout="wide")
st.title("📋 Operations review")
st.caption("Research prototype: human decisions are recorded locally; no carrier or customer actions are executed.")

api_url = st.text_input("FastAPI base URL", os.environ.get("OLIST_API_URL", "http://127.0.0.1:8000")).rstrip("/")


def request_json(method: str, path: str, payload: dict | None = None) -> dict:
    try:
        response = requests.request(method, f"{api_url}{path}", json=payload, timeout=180)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"API request failed: {exc}") from exc


st.subheader("Create investigation cases")
st.write("Re-runs the existing in-process investigation; only its priority shipments become cases.")
source = st.radio("Shipment source", ["Five demo shipments", "Upload CSV"], horizontal=True)
file = st.file_uploader("Shipment feature CSV", type=["csv"]) if source == "Upload CSV" else None
budget = st.slider("Investigation budget (%)", min_value=1, max_value=100, value=10)
try:
    if source == "Five demo shipments":
        orders = orders_from_csv(SAMPLE.read_text(encoding="utf-8"))
    elif file is not None:
        orders = orders_from_csv(file.getvalue().decode("utf-8-sig"))
    else:
        orders = []
except (DashboardError, UnicodeDecodeError, OSError) as exc:
    st.error(f"Could not read shipment data: {exc}")
    orders = []

if st.button("Investigate and create cases", type="primary", disabled=not orders):
    try:
        with st.spinner("Running shipment investigation and saving priority cases..."):
            created = request_json("POST", "/cases/from-investigation", {
                "orders": orders, "top_fraction": budget / 100,
            })
        st.success(f"{len(created['cases'])} priority case(s) returned. Existing cases are reused.")
    except (RuntimeError, KeyError, ValueError) as exc:
        st.error(str(exc))

st.divider()
st.subheader("Operations summary")
try:
    counts = request_json("GET", "/cases/summary")
except (RuntimeError, ValueError) as exc:
    st.error(f"Could not load operations summary: {exc}")
    st.stop()
summary_columns = st.columns(5)
for column, title, key in zip(
    summary_columns,
    ["All cases", "Pending", "Needs information", "Approved", "Rejected"],
    ["total", "pending", "needs_information", "approved", "rejected"],
):
    column.metric(title, int(counts.get(key, 0)))
st.caption("Counts include all stored cases; the queue shows up to 200 most recent matching cases.")

st.subheader("Case queue")
status = st.selectbox(
    "Filter by status", ["all", "pending", "needs_information", "approved", "rejected"]
)
try:
    query = "" if status == "all" else f"?status={status}"
    records = request_json("GET", f"/cases{query}").get("cases", [])
except (RuntimeError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

if not records:
    st.info("No cases match the selected status. Create a case from a shipment batch above.")
    st.stop()

frame = pd.DataFrame([{
    "Case ID": item["id"], "Order": item["order_id"], "Score": item["risk_score"],
    "Status": item["status"], "Created": item["created_at"],
} for item in records])
st.dataframe(frame, hide_index=True, use_container_width=True)

labels = {item["id"]: f"{item['order_id']} · {item['status']} · {item['id'][:8]}" for item in records}
selected = st.selectbox("Case to review", list(labels), format_func=labels.get)
try:
    detail = request_json("GET", f"/cases/{selected}")
except (RuntimeError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

c1, c2 = st.columns(2)
c1.metric("Shipment", detail["order_id"])
c2.metric("Relative delay-risk score", f"{detail['risk_score']:.4f}")
st.caption("Scores are not calibrated probabilities. High ranking does not prove a delay.")
st.markdown("**Recommended check (not an instruction to contact a carrier)**")
st.write(detail["recommendation"])
with st.expander("Deterministic investigation evidence", expanded=True):
    st.json(detail["verified_findings"])
with st.expander("Batch-level AI context (unverified)"):
    if detail.get("ai_context") is None:
        st.info("No valid structured Qwen3 analysis is available.")
    else:
        st.json(detail["ai_context"])
    st.caption("AI text describes the investigation batch, not necessarily this individual order.")

st.markdown("**Decision history**")
history = detail.get("history", [])
if history:
    st.dataframe(pd.DataFrame(history), hide_index=True, use_container_width=True)
else:
    st.caption("No human review has been recorded yet.")

if detail["status"] in ("pending", "needs_information"):
    with st.form(f"review_case_{selected}"):
        reviewer = st.text_input("Reviewer identifier", max_chars=100)
        decision_options = ["needs_information", "approved", "rejected"]
        if detail["status"] == "needs_information":
            decision_options = ["approved", "rejected"]
        decision = st.selectbox(
            "Decision", decision_options,
            format_func=lambda v: {
                "needs_information": "Request more information (non-final)",
                "approved": "Approve (final)",
                "rejected": "Reject (final)",
            }[v],
        )
        notes = st.text_area("Evidence reviewed / reason", max_chars=2000)
        st.caption("Approval means accepting the proposed investigation check, not contacting anyone.")
        st.warning("Approval and rejection are final. Request more information to keep a case open.")
        confirmation = st.checkbox(
            "I confirm this final decision is supported by the available evidence."
        ) if decision in ("approved", "rejected") else True
        submitted = st.form_submit_button("Save review decision", type="primary")
    if submitted:
        if not reviewer.strip() or not notes.strip():
            st.error("Reviewer and reason are required.")
        elif decision in ("approved", "rejected") and not confirmation:
            st.error("Confirm the final decision before saving it.")
        else:
            try:
                request_json("POST", f"/cases/{selected}/review", {
                    "reviewer": reviewer.strip(), "decision": decision, "notes": notes.strip(),
                })
                st.success("Decision saved to SQLite; no external action was performed.")
                st.rerun()
            except (RuntimeError, ValueError) as exc:
                st.error(str(exc))
else:
    st.info("This case has a final decision. The record is read-only.")
