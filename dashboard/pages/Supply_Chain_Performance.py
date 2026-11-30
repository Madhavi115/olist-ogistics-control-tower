"""Historical supply-chain performance: seller handoffs and transportation lanes.

Does not use an API endpoint or alter the existing dashboard/case workflows.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MARTS = ROOT / "artifacts" / "supply_chain_marts"
MARTS = Path(os.getenv("SUPPLY_CHAIN_MARTS_DIR", str(DEFAULT_MARTS)))

st.set_page_config(page_title="Supply Chain Performance | Olist", page_icon="🚚", layout="wide")
st.title("🚚 Supply Chain Performance")
st.caption("Historical seller fulfillment · state-to-state transportation · freight charges")
st.info(
    "Historical Olist **delivered single-item orders** with valid milestones. "
    "Seller shipping deadlines are handoff targets, not carrier SLAs. "
    "All comparisons are descriptive, not causal or live tracking.",
    icon="ℹ️",
)


@st.cache_data(show_spinner=False)
def load_marts(directory: str, modified: float) -> tuple[dict, dict[str, pd.DataFrame]]:
    del modified
    base = Path(directory)
    summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    tables = {
        name: pd.read_csv(base / f"{name}.csv")
        for name in ("handoff", "lanes", "sellers", "monthly", "state_type", "historical_exceptions")
    }
    return summary, tables


summary_path = MARTS / "summary.json"
if not summary_path.is_file():
    st.error("Supply-chain aggregate data not found. Run the preparation script first.")
    st.code(
        'python scripts/build_supply_chain_marts.py --zip "/path/to/archive.zip"',
        language="bash",
    )
    st.caption("For Docker, mount artifacts/supply_chain_marts into the dashboard container.")
    st.stop()

try:
    summary, tables = load_marts(str(MARTS), summary_path.stat().st_mtime)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Failed to load supply-chain marts: {exc}")
    st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Eligible orders", f'{summary["orders"]:,}')
c2.metric("Final late delivery", f'{summary["late_delivery_rate_pct"]:.2f}%')
c3.metric("Late seller handoff", f'{summary["late_handoff_rate_pct"]:.2f}%')
c4.metric("Median carrier transit", f'{summary["median_transit_days"]:.1f} days')
c5.metric("Median freight charged", f'R${summary["median_freight_brl"]:.2f}')

with st.expander("Cohort definitions and data quality"):
    st.write(f'**Scope:** {summary["scope"]}')
    st.write(f'**Late delivery:** {summary["late_delivery_definition"]}')
    st.write(f'**Late handoff:** {summary["late_handoff_definition"]}')
    st.json(summary["data_quality"], expanded=False)
    for note in summary.get("notes", []):
        st.caption(f"• {note}")

tab_handoff, tab_lanes, tab_sellers, tab_exceptions = st.tabs(
    ["Seller handoff", "Transportation lanes", "Seller scorecards", "Historical exceptions"]
)

with tab_handoff:
    st.subheader("Seller handoff compliance vs final delivery")
    handoff = tables["handoff"].copy()
    handoff["handoff_group"] = handoff["late_handoff"].astype(str).map(
        {"True": "Handoff after deadline", "False": "Handoff on time"}
    ).fillna("Unknown")
    fig = px.bar(
        handoff, x="handoff_group", y="late_delivery_rate_pct", text="late_delivery_rate_pct",
        hover_data=["orders", "late_delivery_orders"],
        labels={"handoff_group": "Seller handoff status", "late_delivery_rate_pct": "Final deliveries late (%)"},
        title="Final late-delivery rate by handoff timing",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(yaxis_range=[0, min(100, max(10, handoff.late_delivery_rate_pct.max() * 1.3))])
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        handoff[["handoff_group", "orders", "late_handoff_orders", "late_delivery_orders",
                 "late_delivery_rate_pct", "median_handling_days", "median_transit_days"]],
        hide_index=True, width="stretch",
    )
    st.caption("Each percentage uses the number of eligible orders in its own handoff group.")
    st.subheader("Delivery performance over purchase months")
    monthly = tables["monthly"].copy()
    min_monthly = st.slider("Minimum monthly sample size", 10, 500, 100, step=10)
    mview = monthly.loc[monthly.orders.ge(min_monthly)]
    st.line_chart(mview.set_index("purchase_month")["late_delivery_rate_pct"],
                  x_label="Purchase month", y_label="Late deliveries (%)")
    st.caption("Months below the selected sample size are hidden; boundary months may be incomplete.")

with tab_lanes:
    st.subheader("State-to-state shipping performance")
    lanes = tables["lanes"].copy()
    min_lane = st.slider("Minimum eligible orders per lane", 10, 1000, 100, step=10)
    enough = lanes.loc[lanes.orders.ge(min_lane)].copy()
    same = tables["state_type"].copy()
    same["type"] = same.same_state.astype(str).map(
        {"True": "Within state", "False": "Across states"}
    )
    st.markdown("**Within-state vs cross-state**")
    st.dataframe(same[["type", "orders", "late_delivery_rate_pct", "median_transit_days",
                       "median_freight_brl"]], hide_index=True, width="stretch")
    if enough.empty:
        st.warning("No lane meets the minimum sample-size threshold.")
    else:
        top = enough.nlargest(12, "late_delivery_orders")
        fig = px.bar(
            top.sort_values("late_delivery_orders"), x="late_delivery_orders", y="lane",
            orientation="h", color="late_delivery_rate_pct",
            hover_data=["orders", "median_transit_days", "median_freight_brl"],
            labels={"late_delivery_orders": "Late deliveries (count)", "lane": "Seller → customer",
                    "late_delivery_rate_pct": "Late rate (%)"},
            title="Lanes with the most late deliveries (volume-aware)",
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(
            enough[["lane", "orders", "late_delivery_orders", "late_delivery_rate_pct",
                    "late_handoff_rate_pct", "median_transit_days", "median_freight_brl"]],
            hide_index=True, width="stretch",
        )
        st.download_button("Download eligible lanes", data=enough.to_csv(index=False),
                           file_name="supply_chain_lanes.csv", mime="text/csv")
    st.caption("Freight is the amount charged to the customer, not the logistics provider's internal cost.")

with tab_sellers:
    st.subheader("Seller fulfillment scorecards")
    sellers = tables["sellers"].copy()
    min_seller = st.slider("Minimum eligible orders per seller", 5, 200, 30, step=5)
    qualified = sellers.loc[sellers.orders.ge(min_seller)].copy()
    metric = st.radio("Rank by", ["Late handoff count", "Late handoff rate"], horizontal=True)
    rank_col = "late_handoff_orders" if metric == "Late handoff count" else "late_handoff_rate_pct"
    qualified = qualified.sort_values([rank_col, "orders"], ascending=False)
    st.caption(f"{len(qualified):,} sellers have at least {min_seller} eligible orders. "
               "The rankings describe historical exceptions, not current seller performance.")
    st.dataframe(
        qualified[["seller_id", "seller_state", "orders", "late_handoff_orders",
                   "late_handoff_rate_pct", "late_delivery_orders", "late_delivery_rate_pct",
                   "median_handling_days", "median_transit_days"]],
        hide_index=True, width="stretch",
    )
    st.download_button("Download seller scorecards", qualified.to_csv(index=False),
                       file_name="historical_seller_scorecards.csv", mime="text/csv")

with tab_exceptions:
    st.subheader("Historical exception exploration")
    st.warning("These are completed historical deliveries, **not an active investigation queue**. "
               "No cases are created and no seller or carrier is contacted.")
    candidates = tables["historical_exceptions"].copy()
    choose = st.selectbox("Show", ["Late deliveries", "Late handoffs", "Either exception"])
    if choose == "Late deliveries":
        candidates = candidates.loc[candidates.late_delivery.eq(True)]
    elif choose == "Late handoffs":
        candidates = candidates.loc[candidates.late_handoff.eq(True)]
    st.metric("Historical matching orders", f"{len(candidates):,}")
    st.dataframe(candidates.head(500), hide_index=True, width="stretch")
    st.caption("Showing up to 500 records in the table; download for the full selected cohort.")
    st.download_button("Download selected historical exceptions", candidates.to_csv(index=False),
                       file_name="historical_supply_chain_exceptions.csv", mime="text/csv")
