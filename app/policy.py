"""Deterministic store policy for exchanges.

This module is the *guardrail*: the LLM decides WHAT to try, this code decides
WHETHER it is allowed. It has no I/O and no LLM calls - it takes plain facts
and returns a verdict, so every rule is trivially unit-testable.

Design:
- `ExchangeFacts` is everything a rule may look at (built by tools.py from the DB).
- Each rule is a small function returning a `Violation` or None.
- `evaluate_exchange` runs ALL rules (not just the first failure) so the agent
  can explain every reason to the customer at once.
- Human review is separate from denial: an exchange can be policy-valid but
  still need a person (high value, frequent exchanger).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date

from app.config import POLICY, PolicyConfig


@dataclass(frozen=True)
class ExchangeFacts:
    today: date
    order_status: str
    delivered_on: date | None
    order_total_cents: int
    item_final_sale: bool
    item_category: str
    current_variant_id: str
    current_price_cents: int
    prior_exchanges_for_item: int
    customer_recent_exchanges: int
    # Replacement variant; all None if the requested variant id does not exist.
    new_variant_id: str | None
    new_variant_category: str | None = None
    new_variant_price_cents: int | None = None
    new_variant_stock: int | None = None


@dataclass(frozen=True)
class Violation:
    code: str
    message: str


@dataclass(frozen=True)
class PolicyResult:
    allowed: bool
    violations: tuple[Violation, ...] = ()
    needs_human_review: bool = False
    review_reasons: tuple[str, ...] = ()
    # Positive: customer pays the difference. Negative: customer is refunded.
    price_difference_cents: int = 0
    days_since_delivery: int | None = field(default=None)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["violations"] = [asdict(v) for v in self.violations]
        d["review_reasons"] = list(self.review_reasons)
        return d


Rule = Callable[[ExchangeFacts, PolicyConfig], Violation | None]


# ---------------------------------------------------------------------- rules

def rule_order_delivered(f: ExchangeFacts, cfg: PolicyConfig) -> Violation | None:
    if f.order_status != "delivered" or f.delivered_on is None:
        return Violation("NOT_DELIVERED",
                         f"The order has status '{f.order_status}'; exchanges open after delivery.")
    return None


def rule_within_window(f: ExchangeFacts, cfg: PolicyConfig) -> Violation | None:
    if f.delivered_on is None:
        return None  # covered by rule_order_delivered
    days = (f.today - f.delivered_on).days
    if days > cfg.exchange_window_days:
        return Violation("OUTSIDE_WINDOW",
                         f"Delivered {days} days ago; exchanges are allowed within "
                         f"{cfg.exchange_window_days} days of delivery.")
    return None


def rule_not_final_sale(f: ExchangeFacts, cfg: PolicyConfig) -> Violation | None:
    if f.item_final_sale:
        return Violation("FINAL_SALE", "This item was bought as final sale and can't be exchanged.")
    return None


def rule_exchange_limit(f: ExchangeFacts, cfg: PolicyConfig) -> Violation | None:
    if f.prior_exchanges_for_item >= cfg.max_exchanges_per_item:
        return Violation("ALREADY_EXCHANGED",
                         f"This item has already been exchanged {f.prior_exchanges_for_item} "
                         f"time(s); the limit is {cfg.max_exchanges_per_item}.")
    return None


def rule_replacement_exists(f: ExchangeFacts, cfg: PolicyConfig) -> Violation | None:
    if f.new_variant_id is None:
        return Violation("UNKNOWN_VARIANT", "The requested replacement product/variant doesn't exist.")
    return None


def rule_replacement_differs(f: ExchangeFacts, cfg: PolicyConfig) -> Violation | None:
    if f.new_variant_id is not None and f.new_variant_id == f.current_variant_id:
        return Violation("SAME_VARIANT", "The replacement is identical to the item already owned.")
    return None


def rule_same_category(f: ExchangeFacts, cfg: PolicyConfig) -> Violation | None:
    if f.new_variant_category is not None and f.new_variant_category != f.item_category:
        return Violation("CATEGORY_MISMATCH",
                         f"Exchanges must stay within the same category "
                         f"({f.item_category} -> {f.new_variant_category} isn't allowed).")
    return None


def rule_in_stock(f: ExchangeFacts, cfg: PolicyConfig) -> Violation | None:
    if f.new_variant_stock is not None and f.new_variant_stock <= 0:
        return Violation("OUT_OF_STOCK", "The requested replacement is out of stock.")
    return None


RULES: tuple[Rule, ...] = (
    rule_order_delivered,
    rule_within_window,
    rule_not_final_sale,
    rule_exchange_limit,
    rule_replacement_exists,
    rule_replacement_differs,
    rule_same_category,
    rule_in_stock,
)


def review_reasons(f: ExchangeFacts, cfg: PolicyConfig) -> list[str]:
    reasons = []
    if f.order_total_cents > cfg.human_review_order_total_cents:
        reasons.append(f"Order total exceeds ${cfg.human_review_order_total_cents / 100:.0f}.")
    if f.customer_recent_exchanges >= cfg.frequent_exchange_count:
        reasons.append(f"Customer has {f.customer_recent_exchanges} exchanges in the last "
                       f"{cfg.frequent_exchange_lookback_days} days.")
    return reasons


def evaluate_exchange(facts: ExchangeFacts, cfg: PolicyConfig = POLICY) -> PolicyResult:
    violations = tuple(v for rule in RULES if (v := rule(facts, cfg)) is not None)
    reasons = tuple(review_reasons(facts, cfg))
    price_diff = (
        facts.new_variant_price_cents - facts.current_price_cents
        if facts.new_variant_price_cents is not None else 0
    )
    days = (facts.today - facts.delivered_on).days if facts.delivered_on else None
    return PolicyResult(
        allowed=not violations,
        violations=violations,
        needs_human_review=bool(reasons),
        review_reasons=reasons,
        price_difference_cents=price_diff,
        days_since_delivery=days,
    )
