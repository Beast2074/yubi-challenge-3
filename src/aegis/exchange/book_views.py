"""Snapshot and canonical state-representation builders for `OrderBook`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aegis.core.types import BookLevel, BookSnapshot, Order, Side
from aegis.exchange.models import CancelledOrder, MatchResult, ReplaceResult, RestingOrder

if TYPE_CHECKING:
    from collections.abc import Callable


def shrink_order_in_place(
    *,
    old: RestingOrder,
    new_order: Order,
    bid_levels: dict[int, dict[str, RestingOrder]],
    ask_levels: dict[int, dict[str, RestingOrder]],
    bid_qty: dict[int, int],
    ask_qty: dict[int, int],
    orders: dict[str, RestingOrder],
    adjust_open_qty: Callable[[str, Side, int], None],
) -> ReplaceResult:
    """Reduce resting order quantity at same price while preserving FIFO priority."""
    levels = bid_levels if old.side == Side.BUY else ask_levels
    qty_map = bid_qty if old.side == Side.BUY else ask_qty
    reduced_qty = old.remaining_qty - new_order.qty
    updated = RestingOrder(
        order_id=new_order.client_order_id,
        agent_id=old.agent_id,
        side=old.side,
        price_ticks=old.price_ticks,
        price=old.price,
        remaining_qty=new_order.qty,
        seq=old.seq,
        ts_sim_ns=new_order.ts_sim_ns,
    )
    level = levels[old.price_ticks]
    levels[old.price_ticks] = {
        (new_order.client_order_id if k == old.order_id else k): (
            updated if k == old.order_id else v
        )
        for k, v in level.items()
    }
    qty_map[old.price_ticks] -= reduced_qty
    adjust_open_qty(old.agent_id, old.side, -reduced_qty)
    del orders[old.order_id]
    orders[new_order.client_order_id] = updated
    cxl = CancelledOrder(
        order_id=old.order_id,
        agent_id=old.agent_id,
        side=old.side,
        price=old.price,
        cancelled_qty=reduced_qty,
        reason="replace_reduce",
    )
    match_res = MatchResult(accepted=True, resting=True, fills=(), cancelled=(cxl,), expired_qty=0)
    return ReplaceResult(
        accepted=True,
        old_order_id=old.order_id,
        new_order_id=new_order.client_order_id,
        preserved_priority=True,
        cancelled=(cxl,),
        match_result=match_res,
    )


def collect_resting_orders(
    *,
    bid_levels: dict[int, dict[str, RestingOrder]],
    ask_levels: dict[int, dict[str, RestingOrder]],
    agent_id: str | None = None,
) -> tuple[RestingOrder, ...]:
    """Return resting orders sorted deterministically by price-time priority."""
    all_levels: list[RestingOrder] = []
    for tick in sorted(bid_levels, reverse=True):
        all_levels.extend(bid_levels[tick].values())
    for tick in sorted(ask_levels):
        all_levels.extend(ask_levels[tick].values())
    if agent_id is None:
        return tuple(all_levels)
    return tuple(o for o in all_levels if o.agent_id == agent_id)


def build_book_snapshot(
    *,
    bid_qty: dict[int, int],
    ask_qty: dict[int, int],
    ticks_to_price: Callable[[int], float],
    ts_sim_ns: int,
    seq: int,
    depth: int,
) -> BookSnapshot:
    """Return top-`depth` bid/ask depth snapshot."""
    bid_ticks = sorted(bid_qty, reverse=True)[:depth]
    ask_ticks = sorted(ask_qty)[:depth]
    bids = tuple(BookLevel(ticks_to_price(t), bid_qty[t]) for t in bid_ticks)
    asks = tuple(BookLevel(ticks_to_price(t), ask_qty[t]) for t in ask_ticks)
    return BookSnapshot(ts_sim_ns=ts_sim_ns, seq=seq, bids=bids, asks=asks)


def build_book_state_repr(
    *,
    bid_levels: dict[int, dict[str, RestingOrder]],
    ask_levels: dict[int, dict[str, RestingOrder]],
    ticks_to_price: Callable[[int], float],
) -> dict[str, object]:
    """Return canonical deterministic book state representation for hashing."""
    bids = [
        {
            "price": ticks_to_price(t),
            "orders": [
                {"id": o.order_id, "agent": o.agent_id, "qty": o.remaining_qty, "seq": o.seq}
                for o in bid_levels[t].values()
            ],
        }
        for t in sorted(bid_levels, reverse=True)
    ]
    asks = [
        {
            "price": ticks_to_price(t),
            "orders": [
                {"id": o.order_id, "agent": o.agent_id, "qty": o.remaining_qty, "seq": o.seq}
                for o in ask_levels[t].values()
            ],
        }
        for t in sorted(ask_levels)
    ]
    return {"bids": bids, "asks": asks}
