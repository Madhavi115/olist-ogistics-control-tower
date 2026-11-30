"""Synthetic tests: no Olist dataset required in GitHub CI."""

import pandas as pd
import pytest

from olist_logistics.supply_chain_intelligence import build_order_cohort, create_marts


def _tables():
    return {
        "orders": pd.DataFrame([
            {"order_id": "a", "customer_id": "c1", "order_status": "delivered",
             "order_purchase_timestamp": "2018-01-01 08:00:00",
             "order_delivered_carrier_date": "2018-01-03 09:00:00",
             "order_delivered_customer_date": "2018-01-05 12:00:00",
             "order_estimated_delivery_date": "2018-01-05 00:00:00"},
            {"order_id": "b", "customer_id": "c2", "order_status": "delivered",
             "order_purchase_timestamp": "2018-01-01 08:00:00",
             "order_delivered_carrier_date": "2018-01-05 09:00:00",
             "order_delivered_customer_date": "2018-01-08 12:00:00",
             "order_estimated_delivery_date": "2018-01-06 00:00:00"},
            {"order_id": "multi", "customer_id": "c1", "order_status": "delivered",
             "order_purchase_timestamp": "2018-01-01 08:00:00",
             "order_delivered_carrier_date": "2018-01-02 09:00:00",
             "order_delivered_customer_date": "2018-01-04 10:00:00",
             "order_estimated_delivery_date": "2018-01-06 00:00:00"},
        ]),
        "items": pd.DataFrame([
            {"order_id": "a", "order_item_id": 1, "seller_id": "s1",
             "shipping_limit_date": "2018-01-04 09:00:00", "freight_value": 10.0},
            {"order_id": "b", "order_item_id": 1, "seller_id": "s2",
             "shipping_limit_date": "2018-01-04 09:00:00", "freight_value": 20.0},
            {"order_id": "multi", "order_item_id": 1, "seller_id": "s1",
             "shipping_limit_date": "2018-01-04 09:00:00", "freight_value": 10.0},
            {"order_id": "multi", "order_item_id": 2, "seller_id": "s2",
             "shipping_limit_date": "2018-01-04 09:00:00", "freight_value": 20.0},
        ]),
        "customers": pd.DataFrame([{"customer_id": "c1", "customer_state": "SP"},
                                   {"customer_id": "c2", "customer_state": "RJ"}]),
        "sellers": pd.DataFrame([{"seller_id": "s1", "seller_state": "SP"},
                                 {"seller_id": "s2", "seller_state": "SP"}]),
    }


def test_single_item_cohort_and_date_only_delivery_rule():
    cohort, quality = build_order_cohort(_tables())
    assert len(cohort) == 2
    assert quality["delivered_single_item_joined"] == 2
    a = cohort.set_index("order_id").loc["a"]
    b = cohort.set_index("order_id").loc["b"]
    assert not bool(a.late_delivery)  # delivered later *same date*, not late
    assert not bool(a.late_handoff)
    assert bool(b.late_delivery)
    assert bool(b.late_handoff)
    assert b.lane == "SP → RJ"
    assert abs(float(a.transit_days) - (2 + 3 / 24)) < 0.0001


def test_denominators_and_lanes_not_join_fanned_out():
    cohort, _ = build_order_cohort(_tables())
    marts = create_marts(cohort)
    assert len(marts["lanes"]) == 2
    assert int(marts["lanes"].orders.sum()) == 2
    assert int(marts["handoff"].orders.sum()) == 2
    assert len(marts["historical_exceptions"]) == 1
    assert set(marts["historical_exceptions"].order_id) == {"b"}


def test_invalid_chronology_is_excluded_and_counted():
    tables = _tables()
    tables["orders"].loc[0, "order_delivered_carrier_date"] = "2017-12-30 09:00:00"
    cohort, quality = build_order_cohort(tables)
    assert len(cohort) == 1
    assert quality["excluded_invalid_chronology"] == 1


def test_missing_shipping_deadline_is_excluded():
    tables = _tables()
    tables["items"].loc[0, "shipping_limit_date"] = None
    cohort, quality = build_order_cohort(tables)
    assert len(cohort) == 1
    assert quality["excluded_missing_milestones"] == 1


def test_duplicate_order_keys_rejected():
    tables = _tables()
    tables["orders"] = pd.concat([tables["orders"], tables["orders"].iloc[:1]])
    with pytest.raises(ValueError, match="must be unique"):
        build_order_cohort(tables)


def test_duplicate_item_keys_rejected():
    tables = _tables()
    tables["items"] = pd.concat([tables["items"], tables["items"].iloc[:1]])
    with pytest.raises(ValueError, match="Duplicate order item"):
        build_order_cohort(tables)
