"""Historical Olist seller-fulfillment and shipping-lane analytics.

Uses a deliberately narrow single-item delivered-order cohort, so each order
maps to exactly one seller, shipping deadline and freight charge. All delay
outcomes are retrospective; this module does not operate a live carrier system.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

DATASETS = {
    "orders": ("olist_orders_dataset.csv", [
        "order_id", "customer_id", "order_status", "order_purchase_timestamp",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]),
    "items": ("olist_order_items_dataset.csv", [
        "order_id", "order_item_id", "seller_id", "shipping_limit_date", "freight_value",
    ]),
    "customers": ("olist_customers_dataset.csv", ["customer_id", "customer_state"]),
    "sellers": ("olist_sellers_dataset.csv", ["seller_id", "seller_state"]),
}

DATE_FIELDS = (
    "order_purchase_timestamp", "order_delivered_carrier_date",
    "order_delivered_customer_date", "order_estimated_delivery_date",
    "shipping_limit_date",
)


def load_tables(*, zip_path: str | Path | None = None,
                data_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load only needed columns; accepts either original ZIP or extracted CSV folder."""
    if (zip_path is None) == (data_dir is None):
        raise ValueError("Provide exactly one of --zip or --data-dir")
    tables = {}
    with (ZipFile(zip_path) if zip_path is not None else nullcontext()) as archive:
        for name, (filename, cols) in DATASETS.items():
            if archive is not None:
                with archive.open(filename) as handle:
                    tables[name] = pd.read_csv(handle, usecols=cols)
            else:
                tables[name] = pd.read_csv(Path(data_dir) / filename, usecols=cols)
    return tables


def _unique(frame: pd.DataFrame, key: str, table: str) -> None:
    if frame[key].isna().any() or not frame[key].is_unique:
        raise ValueError(f"{table}.{key} must be unique and non-null")


def build_order_cohort(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Create a 1-row-per-order cohort with defensible, explicit time definitions.

    - Single-item, delivered orders only; avoids arbitrarily assigning a seller
      shipping deadline or shipping lane to multi-seller orders.
    - Seller handoff late: carrier handoff timestamp > item shipping deadline.
    - Final delivery late: delivery calendar date > estimated calendar date.
      Olist estimate timestamps are frequently at 00:00; time comparison would
      incorrectly flag same-day arrivals.
    - Invalid or missing milestone chronology is excluded from all derived KPIs.
    """
    orders = tables["orders"].copy()
    items = tables["items"].copy()
    customers = tables["customers"].copy()
    sellers = tables["sellers"].copy()
    for frame, key, name in [(orders, "order_id", "orders"),
                              (customers, "customer_id", "customers"),
                              (sellers, "seller_id", "sellers")]:
        _unique(frame, key, name)
    if items[["order_id", "order_item_id"]].isna().any().any():
        raise ValueError("items order_id and order_item_id must be non-null")
    if items.duplicated(["order_id", "order_item_id"]).any():
        raise ValueError("Duplicate order item keys")

    n_items = items.groupby("order_id").size()
    single_item_ids = n_items[n_items.eq(1)].index
    one_item = items.loc[items.order_id.isin(single_item_ids)].copy()
    if not one_item["order_id"].is_unique:
        raise ValueError("Single-item selection created duplicates")

    base = (
        orders.loc[orders.order_status.eq("delivered")]
        .merge(one_item, on="order_id", how="inner", validate="1:1")
        .merge(customers, on="customer_id", how="left", validate="m:1")
        .merge(sellers, on="seller_id", how="left", validate="m:1")
    )
    delivered_single_item = len(base)
    for col in DATE_FIELDS:
        base[col] = pd.to_datetime(base[col], errors="coerce")
    timestamp_complete = base[list(DATE_FIELDS)].notna().all(axis=1)
    state_complete = base[["customer_state", "seller_state"]].notna().all(axis=1)
    freight_complete = pd.to_numeric(base["freight_value"], errors="coerce").notna()
    chronology = (
        base["order_purchase_timestamp"].le(base["order_delivered_carrier_date"])
        & base["order_delivered_carrier_date"].le(base["order_delivered_customer_date"])
        & base["order_purchase_timestamp"].le(base["order_estimated_delivery_date"])
    )
    valid = timestamp_complete & state_complete & freight_complete & chronology
    cohort = base.loc[valid].copy()
    cohort["late_handoff"] = (
        cohort.order_delivered_carrier_date > cohort.shipping_limit_date
    )
    cohort["late_delivery"] = (
        cohort.order_delivered_customer_date.dt.normalize()
        > cohort.order_estimated_delivery_date.dt.normalize()
    )
    seconds = 86400.0
    cohort["handling_days"] = (
        cohort.order_delivered_carrier_date - cohort.order_purchase_timestamp
    ).dt.total_seconds() / seconds
    cohort["transit_days"] = (
        cohort.order_delivered_customer_date - cohort.order_delivered_carrier_date
    ).dt.total_seconds() / seconds
    cohort["end_to_end_days"] = (
        cohort.order_delivered_customer_date - cohort.order_purchase_timestamp
    ).dt.total_seconds() / seconds
    cohort["delivery_days_late"] = (
        cohort.order_delivered_customer_date.dt.normalize()
        - cohort.order_estimated_delivery_date.dt.normalize()
    ).dt.days.clip(lower=0)
    cohort["handoff_hours_late"] = (
        (cohort.order_delivered_carrier_date - cohort.shipping_limit_date)
        .dt.total_seconds() / 3600.0
    ).clip(lower=0)
    cohort["same_state"] = cohort.seller_state.eq(cohort.customer_state)
    cohort["lane"] = cohort.seller_state + " → " + cohort.customer_state
    cohort["purchase_month"] = cohort.order_purchase_timestamp.dt.strftime("%Y-%m")
    cohort["freight_value"] = pd.to_numeric(cohort.freight_value)

    quality = {
        "source_orders": int(len(orders)),
        "source_item_rows": int(len(items)),
        "delivered_single_item_joined": int(delivered_single_item),
        "excluded_missing_milestones": int((~timestamp_complete).sum()),
        "excluded_missing_state": int((~state_complete).sum()),
        "excluded_missing_freight": int((~freight_complete).sum()),
        "excluded_invalid_chronology": int((~chronology).sum()),
        "eligible_single_item_delivered": int(len(cohort)),
    }
    return cohort, quality


def _aggregate(grouped) -> pd.DataFrame:
    result = grouped.agg(
        orders=("order_id", "size"),
        late_delivery_orders=("late_delivery", "sum"),
        late_handoff_orders=("late_handoff", "sum"),
        median_handling_days=("handling_days", "median"),
        median_transit_days=("transit_days", "median"),
        median_end_to_end_days=("end_to_end_days", "median"),
        median_freight_brl=("freight_value", "median"),
    ).reset_index()
    result["late_delivery_rate_pct"] = (100 * result.late_delivery_orders / result.orders).round(2)
    result["late_handoff_rate_pct"] = (100 * result.late_handoff_orders / result.orders).round(2)
    return result


def create_marts(cohort: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return denominator-aware tables; lanes and sellers are historic, not live."""
    lanes = _aggregate(cohort.groupby(["seller_state", "customer_state", "lane"], dropna=False))
    lanes = lanes.sort_values(["late_delivery_orders", "orders"], ascending=False)
    sellers = _aggregate(cohort.groupby(["seller_id", "seller_state"], dropna=False))
    sellers = sellers.sort_values(["late_handoff_orders", "orders"], ascending=False)
    handoff = _aggregate(cohort.groupby("late_handoff", dropna=False))
    monthly = _aggregate(cohort.groupby("purchase_month", dropna=False)).sort_values("purchase_month")
    state_type = _aggregate(cohort.groupby("same_state", dropna=False))
    exceptions = cohort.loc[cohort.late_delivery | cohort.late_handoff, [
        "order_id", "seller_id", "seller_state", "customer_state", "lane",
        "late_handoff", "late_delivery", "handoff_hours_late",
        "delivery_days_late", "handling_days", "transit_days", "freight_value",
    ]].copy()
    exceptions = exceptions.sort_values(
        ["late_delivery", "delivery_days_late", "handoff_hours_late"],
        ascending=False,
    )
    return {"lanes": lanes, "sellers": sellers, "handoff": handoff,
            "monthly": monthly, "state_type": state_type,
            "historical_exceptions": exceptions}


def build_marts(*, zip_path: str | Path | None = None,
                data_dir: str | Path | None = None,
                output_dir: str | Path = "artifacts/supply_chain_marts") -> dict:
    """Compute and write small CSV/JSON marts; never writes raw CSV data."""
    cohort, quality = build_order_cohort(load_tables(zip_path=zip_path, data_dir=data_dir))
    if cohort.empty:
        raise ValueError("No valid delivered single-item orders with complete milestones")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    marts = create_marts(cohort)
    for name, frame in marts.items():
        frame.to_csv(output / f"{name}.csv", index=False, float_format="%.5f")
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Historical delivered single-item orders with valid logistics milestones",
        "late_delivery_definition": "delivery calendar date > estimated calendar date",
        "late_handoff_definition": "carrier handoff timestamp > seller shipping-limit timestamp",
        "orders": len(cohort),
        "late_delivery_orders": int(cohort.late_delivery.sum()),
        "late_delivery_rate_pct": round(100 * cohort.late_delivery.mean(), 2),
        "late_handoff_orders": int(cohort.late_handoff.sum()),
        "late_handoff_rate_pct": round(100 * cohort.late_handoff.mean(), 2),
        "median_handling_days": round(float(cohort.handling_days.median()), 2),
        "median_transit_days": round(float(cohort.transit_days.median()), 2),
        "median_freight_brl": round(float(cohort.freight_value.median()), 2),
        "data_quality": quality,
        "notes": [
            "Observational historical associations; no causal claim or live shipment tracking.",
            "Freight amount is charged to customers, not carrier operating cost.",
            "Multi-item orders are excluded to avoid ambiguous seller or lane attribution.",
            "A shipping deadline is a seller-to-carrier handoff target, not a carrier SLA.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
