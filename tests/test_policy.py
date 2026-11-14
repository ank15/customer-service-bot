"""Unit tests for each policy rule. No DB, no LLM - pure functions."""

from dataclasses import replace
from datetime import date, timedelta

import pytest

from app.config import PolicyConfig
from app.policy import ExchangeFacts, evaluate_exchange

TODAY = date(2026, 11, 13)
CFG = PolicyConfig()


def valid_facts(**overrides) -> ExchangeFacts:
    """A request that passes every rule; each test breaks exactly one thing."""
    base = ExchangeFacts(
        today=TODAY, order_status="delivered", delivered_on=TODAY - timedelta(days=10),
        order_total_cents=2500, item_final_sale=False, item_category="tops",
        current_variant_id="P100-M-BLK", current_price_cents=2500,
        prior_exchanges_for_item=0, customer_recent_exchanges=0,
        new_variant_id="P100-L-BLK", new_variant_category="tops",
        new_variant_price_cents=2500, new_variant_stock=5,
    )
    return replace(base, **overrides)


def codes(result):
    return {v.code for v in result.violations}


def test_valid_request_is_allowed():
    r = evaluate_exchange(valid_facts(), CFG)
    assert r.allowed and not r.violations and not r.needs_human_review
    assert r.price_difference_cents == 0
    assert r.days_since_delivery == 10


@pytest.mark.parametrize("days, allowed", [(0, True), (29, True), (30, True), (31, False)])
def test_window_boundary_is_inclusive(days, allowed):
    r = evaluate_exchange(valid_facts(delivered_on=TODAY - timedelta(days=days)), CFG)
    assert r.allowed is allowed
    assert ("OUTSIDE_WINDOW" in codes(r)) is (not allowed)


@pytest.mark.parametrize("overrides, code", [
    ({"order_status": "shipped", "delivered_on": None}, "NOT_DELIVERED"),
    ({"item_final_sale": True}, "FINAL_SALE"),
    ({"prior_exchanges_for_item": 1}, "ALREADY_EXCHANGED"),
    ({"new_variant_id": None, "new_variant_category": None,
      "new_variant_price_cents": None, "new_variant_stock": None}, "UNKNOWN_VARIANT"),
    ({"new_variant_id": "P100-M-BLK"}, "SAME_VARIANT"),
    ({"new_variant_category": "shoes"}, "CATEGORY_MISMATCH"),
    ({"new_variant_stock": 0}, "OUT_OF_STOCK"),
])
def test_each_rule_denies(overrides, code):
    r = evaluate_exchange(valid_facts(**overrides), CFG)
    assert not r.allowed
    assert codes(r) == {code}  # exactly one rule fires


def test_all_violations_are_reported_together():
    r = evaluate_exchange(valid_facts(item_final_sale=True, new_variant_stock=0,
                                      delivered_on=TODAY - timedelta(days=40)), CFG)
    assert codes(r) == {"FINAL_SALE", "OUT_OF_STOCK", "OUTSIDE_WINDOW"}


@pytest.mark.parametrize("new_price, expected", [(3000, 500), (2000, -500), (2500, 0)])
def test_price_difference_sign(new_price, expected):
    r = evaluate_exchange(valid_facts(new_variant_price_cents=new_price), CFG)
    assert r.allowed and r.price_difference_cents == expected


def test_high_value_order_needs_review_but_is_not_denied():
    r = evaluate_exchange(valid_facts(order_total_cents=65_000), CFG)
    assert r.allowed and r.needs_human_review and len(r.review_reasons) == 1


def test_frequent_exchanger_needs_review():
    r = evaluate_exchange(valid_facts(customer_recent_exchanges=3), CFG)
    assert r.needs_human_review
    assert not evaluate_exchange(valid_facts(customer_recent_exchanges=2), CFG).needs_human_review


def test_config_is_respected():
    strict = PolicyConfig(exchange_window_days=7)
    assert not evaluate_exchange(valid_facts(), strict).allowed
