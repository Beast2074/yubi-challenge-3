"""Exchange order-book data models and execution result helpers."""

from __future__ import annotations

from dataclasses import dataclass

from aegis.core.types import Fill, Order, Side


@dataclass(slots=True)
class RestingOrder:
    """Mutable resting order tracked inside an active price level."""

    order_id: str
    agent_id: str
    side: Side
    price_ticks: int
    price: float
    remaining_qty: int
    seq: int
    ts_sim_ns: int


@dataclass(frozen=True, slots=True)
class CancelledOrder:
    """Record of a resting order removed by explicit cancel or self-trade prevention."""

    order_id: str
    agent_id: str
    side: Side
    price: float
    cancelled_qty: int
    reason: str


@dataclass(frozen=True, slots=True)
class MatchResult:
    """Outcome of submitting a single order to the book."""

    accepted: bool
    resting: bool
    fills: tuple[Fill, ...]
    cancelled: tuple[CancelledOrder, ...]
    expired_qty: int
    reject_reason: str | None = None


@dataclass(frozen=True, slots=True)
class CancelResult:
    """Outcome of cancelling an order by `client_order_id`."""

    accepted: bool
    order_id: str
    cancelled: CancelledOrder | None
    reject_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ReplaceResult:
    """Outcome of an atomic cancel/replace instruction."""

    accepted: bool
    old_order_id: str
    new_order_id: str
    preserved_priority: bool
    cancelled: tuple[CancelledOrder, ...]
    match_result: MatchResult | None
    reject_reason: str | None = None


def reject_match(reason: str) -> MatchResult:
    """Construct a rejected `MatchResult` with empty fills and cancels."""
    return MatchResult(
        accepted=False,
        resting=False,
        fills=(),
        cancelled=(),
        expired_qty=0,
        reject_reason=reason,
    )


def reject_replace(old_id: str, new_id: str, reason: str) -> ReplaceResult:
    """Construct a rejected `ReplaceResult` leaving resting state intact."""
    return ReplaceResult(
        accepted=False,
        old_order_id=old_id,
        new_order_id=new_id,
        preserved_priority=False,
        cancelled=(),
        match_result=None,
        reject_reason=reason,
    )


def make_fill_pair(
    *,
    trade_seq: int,
    order: Order,
    maker: RestingOrder,
    trade_qty: int,
    taker_fee_per_share: float,
    maker_rebate_per_share: float,
) -> tuple[Fill, Fill]:
    """Create paired taker and maker `Fill` records for a single matched trade."""
    taker_fee = round(taker_fee_per_share * trade_qty, 10)
    maker_fee = round(-maker_rebate_per_share * trade_qty, 10)
    taker_fill = Fill(
        exec_id=f"trd-{trade_seq}-T",
        client_order_id=order.client_order_id,
        agent_id=order.agent_id,
        side=order.side,
        price=maker.price,
        qty=trade_qty,
        fee=taker_fee,
        ts_sim_ns=order.ts_sim_ns,
        is_maker=False,
    )
    maker_fill = Fill(
        exec_id=f"trd-{trade_seq}-M",
        client_order_id=maker.order_id,
        agent_id=maker.agent_id,
        side=maker.side,
        price=maker.price,
        qty=trade_qty,
        fee=maker_fee,
        ts_sim_ns=order.ts_sim_ns,
        is_maker=True,
    )
    return taker_fill, maker_fill
