"""Price-time priority limit order book matching engine.

Invariants:
    - Resting bids are ordered highest price first, FIFO by arrival sequence per level.
    - Resting asks are ordered lowest price first, FIFO by arrival sequence per level.
    - Best bid tick < best ask tick whenever both sides are non-empty (no crossed book).
    - Self-trade prevention (`EXPIRE_MAKER`): no agent can fill against its own resting order.
    - `POST_ONLY` orders never cross the resting book and leave the book unchanged on reject.
    - Every fill uses the resting maker's price and non-negative integer lot-aligned quantities.
"""

from __future__ import annotations

import heapq
import math

from aegis.core.types import BookLevel, BookSnapshot, Fill, Order, OrderType, Side
from aegis.exchange.models import (
    CancelledOrder,
    CancelResult,
    MatchResult,
    ReplaceResult,
    RestingOrder,
    make_fill_pair,
    reject_match,
    reject_replace,
)


class OrderBook:
    """Fast O(1)-level price-time priority order book."""

    def __init__(
        self,
        *,
        tick_size: float = 0.01,
        lot_size: int = 1,
        maker_rebate_per_share: float = 0.001,
        taker_fee_per_share: float = 0.002,
    ) -> None:
        if tick_size <= 0.0 or not math.isfinite(tick_size):
            raise ValueError(f"tick_size must be finite and > 0, got {tick_size}")
        if lot_size < 1:
            raise ValueError(f"lot_size must be >= 1, got {lot_size}")
        self.tick_size = float(tick_size)
        self.lot_size = int(lot_size)
        self.maker_rebate_per_share = float(maker_rebate_per_share)
        self.taker_fee_per_share = float(taker_fee_per_share)

        self._bid_levels: dict[int, dict[str, RestingOrder]] = {}
        self._ask_levels: dict[int, dict[str, RestingOrder]] = {}
        self._bid_qty: dict[int, int] = {}
        self._ask_qty: dict[int, int] = {}
        self._bid_heap: list[int] = []  # stores -price_ticks
        self._ask_heap: list[int] = []  # stores +price_ticks
        self._orders: dict[str, RestingOrder] = {}
        self._seen_order_ids: set[str] = set()
        self._order_seq: int = 0
        self._trade_seq: int = 0

    def price_to_ticks(self, price: float) -> int:
        """Convert positive tick-aligned float price to exact integer tick."""
        if not math.isfinite(price) or price <= 0.0:
            raise ValueError(f"Price must be finite and > 0, got {price}")
        ticks = round(price / self.tick_size)
        if ticks < 1:
            raise ValueError(f"Price {price} maps below 1 tick")
        if abs(price - ticks * self.tick_size) > 1e-8 * max(1.0, abs(price)):
            raise ValueError(f"Price {price} is not aligned to tick_size={self.tick_size}")
        return int(ticks)

    def ticks_to_price(self, ticks: int) -> float:
        """Convert integer ticks back to canonical rounded float price."""
        return round(ticks * self.tick_size, 10)

    def _prune_bid_heap(self) -> None:
        while self._bid_heap and -self._bid_heap[0] not in self._bid_levels:
            heapq.heappop(self._bid_heap)

    def _prune_ask_heap(self) -> None:
        while self._ask_heap and self._ask_heap[0] not in self._ask_levels:
            heapq.heappop(self._ask_heap)

    def best_bid_ticks(self) -> int | None:
        """Return highest resting bid price in ticks, or None if book side empty."""
        self._prune_bid_heap()
        return -self._bid_heap[0] if self._bid_heap else None

    def best_ask_ticks(self) -> int | None:
        """Return lowest resting ask price in ticks, or None if book side empty."""
        self._prune_ask_heap()
        return self._ask_heap[0] if self._ask_heap else None

    def best_bid(self) -> BookLevel | None:
        """Return best bid price level, or None."""
        tick = self.best_bid_ticks()
        return None if tick is None else BookLevel(self.ticks_to_price(tick), self._bid_qty[tick])

    def best_ask(self) -> BookLevel | None:
        """Return best ask price level, or None."""
        tick = self.best_ask_ticks()
        return None if tick is None else BookLevel(self.ticks_to_price(tick), self._ask_qty[tick])

    def mid_price(self) -> float | None:
        """Return top-of-book mid price if both sides exist."""
        b = self.best_bid_ticks()
        a = self.best_ask_ticks()
        if b is None or a is None:
            return None
        return 0.5 * (self.ticks_to_price(b) + self.ticks_to_price(a))

    def _would_cross(self, side: Side, price_ticks: int) -> bool:
        if side == Side.BUY:
            best_opp = self.best_ask_ticks()
            return best_opp is not None and price_ticks >= best_opp
        best_opp = self.best_bid_ticks()
        return best_opp is not None and price_ticks <= best_opp

    def _rebuild_heap(self, side: Side) -> None:
        if side == Side.BUY:
            self._bid_heap = [-t for t in self._bid_levels]
            heapq.heapify(self._bid_heap)
        else:
            self._ask_heap = list(self._ask_levels)
            heapq.heapify(self._ask_heap)

    def _add_resting(self, order: Order, price_ticks: int, qty: int) -> None:
        self._order_seq += 1
        resting = RestingOrder(
            order_id=order.client_order_id,
            agent_id=order.agent_id,
            side=order.side,
            price_ticks=price_ticks,
            price=self.ticks_to_price(price_ticks),
            remaining_qty=qty,
            seq=self._order_seq,
            ts_sim_ns=order.ts_sim_ns,
        )
        levels = self._bid_levels if order.side == Side.BUY else self._ask_levels
        qty_map = self._bid_qty if order.side == Side.BUY else self._ask_qty
        level = levels.get(price_ticks)
        if level is None:
            level = {}
            levels[price_ticks] = level
            qty_map[price_ticks] = 0
            heap = self._bid_heap if order.side == Side.BUY else self._ask_heap
            heapq.heappush(heap, -price_ticks if order.side == Side.BUY else price_ticks)
            if len(heap) > 2 * len(levels) + 64:
                self._rebuild_heap(order.side)
        level[resting.order_id] = resting
        qty_map[price_ticks] += qty
        self._orders[resting.order_id] = resting

    def _remove_resting(self, resting: RestingOrder) -> None:
        levels = self._bid_levels if resting.side == Side.BUY else self._ask_levels
        qty_map = self._bid_qty if resting.side == Side.BUY else self._ask_qty
        level = levels[resting.price_ticks]
        del level[resting.order_id]
        qty_map[resting.price_ticks] -= resting.remaining_qty
        if not level:
            del levels[resting.price_ticks]
            del qty_map[resting.price_ticks]
        del self._orders[resting.order_id]

    def _validate_order(self, order: Order) -> tuple[int | None, str | None]:
        if order.client_order_id in self._seen_order_ids:
            return None, "duplicate_order_id"
        if order.qty <= 0 or order.qty % self.lot_size != 0:
            return None, "invalid_qty"
        try:
            ticks = self.price_to_ticks(order.price)
        except ValueError:
            return None, "invalid_price"
        return ticks, None

    def _stp_cancel_maker(self, maker: RestingOrder) -> CancelledOrder:
        cancelled = CancelledOrder(
            order_id=maker.order_id,
            agent_id=maker.agent_id,
            side=maker.side,
            price=maker.price,
            cancelled_qty=maker.remaining_qty,
            reason="self_trade_prevention",
        )
        self._remove_resting(maker)
        return cancelled

    def _make_fills(self, order: Order, maker: RestingOrder, trade_qty: int) -> tuple[Fill, Fill]:
        self._trade_seq += 1
        return make_fill_pair(
            trade_seq=self._trade_seq,
            order=order,
            maker=maker,
            trade_qty=trade_qty,
            taker_fee_per_share=self.taker_fee_per_share,
            maker_rebate_per_share=self.maker_rebate_per_share,
        )

    def _match_against_book(
        self, order: Order, price_ticks: int
    ) -> tuple[int, list[Fill], list[CancelledOrder]]:
        remaining = order.qty
        fills: list[Fill] = []
        stp_cancelled: list[CancelledOrder] = []
        opp_levels = self._ask_levels if order.side == Side.BUY else self._bid_levels
        opp_qty = self._ask_qty if order.side == Side.BUY else self._bid_qty
        opp_best_fn = self.best_ask_ticks if order.side == Side.BUY else self.best_bid_ticks

        while remaining > 0:
            best_opp = opp_best_fn()
            if best_opp is None:
                break
            if (order.side == Side.BUY and price_ticks < best_opp) or (
                order.side == Side.SELL and price_ticks > best_opp
            ):
                break
            level = opp_levels[best_opp]
            maker = next(iter(level.values()))
            if maker.agent_id == order.agent_id:
                stp_cancelled.append(self._stp_cancel_maker(maker))
                continue

            trade_qty = min(remaining, maker.remaining_qty)
            fills.extend(self._make_fills(order, maker, trade_qty))
            remaining -= trade_qty
            maker.remaining_qty -= trade_qty
            opp_qty[best_opp] -= trade_qty
            if maker.remaining_qty == 0:
                del level[maker.order_id]
                del self._orders[maker.order_id]
                if not level:
                    del opp_levels[best_opp]
                    del opp_qty[best_opp]
        return remaining, fills, stp_cancelled

    def submit(self, order: Order) -> MatchResult:
        """Submit an order (`LIMIT`, `IOC`, or `POST_ONLY`) and return match outcome."""
        price_ticks, err = self._validate_order(order)
        if err is not None or price_ticks is None:
            return reject_match(err or "invalid_order")
        self._seen_order_ids.add(order.client_order_id)

        if order.order_type == OrderType.POST_ONLY and self._would_cross(order.side, price_ticks):
            return reject_match("post_only_would_cross")

        remaining, fills, stp_cancelled = self._match_against_book(order, price_ticks)
        resting = False
        expired_qty = 0
        if remaining > 0:
            if order.order_type in (OrderType.LIMIT, OrderType.POST_ONLY):
                self._add_resting(order, price_ticks, remaining)
                resting = True
            else:
                expired_qty = remaining

        return MatchResult(
            accepted=True,
            resting=resting,
            fills=tuple(fills),
            cancelled=tuple(stp_cancelled),
            expired_qty=expired_qty,
        )

    def cancel(self, client_order_id: str) -> CancelResult:
        """Cancel a resting order by `client_order_id`."""
        resting = self._orders.get(client_order_id)
        if resting is None:
            return CancelResult(
                accepted=False,
                order_id=client_order_id,
                cancelled=None,
                reject_reason="unknown_or_closed",
            )
        cancelled = CancelledOrder(
            order_id=resting.order_id,
            agent_id=resting.agent_id,
            side=resting.side,
            price=resting.price,
            cancelled_qty=resting.remaining_qty,
            reason="user_cancel",
        )
        self._remove_resting(resting)
        return CancelResult(accepted=True, order_id=client_order_id, cancelled=cancelled)

    def _shrink_in_place(self, old: RestingOrder, new_order: Order) -> ReplaceResult:
        self._seen_order_ids.add(new_order.client_order_id)
        levels = self._bid_levels if old.side == Side.BUY else self._ask_levels
        qty_map = self._bid_qty if old.side == Side.BUY else self._ask_qty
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
        del self._orders[old.order_id]
        self._orders[new_order.client_order_id] = updated
        cancelled = (
            CancelledOrder(
                order_id=old.order_id,
                agent_id=old.agent_id,
                side=old.side,
                price=old.price,
                cancelled_qty=reduced_qty,
                reason="replace_reduce",
            ),
        )
        match_res = MatchResult(
            accepted=True, resting=True, fills=(), cancelled=cancelled, expired_qty=0
        )
        return ReplaceResult(
            accepted=True,
            old_order_id=old.order_id,
            new_order_id=new_order.client_order_id,
            preserved_priority=True,
            cancelled=cancelled,
            match_result=match_res,
        )

    def replace(self, old_order_id: str, new_order: Order) -> ReplaceResult:
        """Atomically replace a resting order.

        Reducing quantity at the same price preserves FIFO time priority for
        `LIMIT`/`POST_ONLY`; changing price or increasing size cancels and resubmits.
        """
        old = self._orders.get(old_order_id)
        if old is None:
            return reject_replace(old_order_id, new_order.client_order_id, "unknown_or_closed")
        if new_order.agent_id != old.agent_id or new_order.side != old.side:
            return reject_replace(
                old_order_id, new_order.client_order_id, "immutable_agent_or_side"
            )
        price_ticks, err = self._validate_order(new_order)
        if err is not None or price_ticks is None:
            return reject_replace(old_order_id, new_order.client_order_id, err or "invalid_order")

        if (
            new_order.order_type in (OrderType.LIMIT, OrderType.POST_ONLY)
            and price_ticks == old.price_ticks
            and new_order.qty <= old.remaining_qty
        ):
            return self._shrink_in_place(old, new_order)

        if new_order.order_type == OrderType.POST_ONLY and self._would_cross(
            new_order.side, price_ticks
        ):
            return reject_replace(old_order_id, new_order.client_order_id, "post_only_would_cross")

        cancel_res = self.cancel(old_order_id)
        match_res = self.submit(new_order)
        prior_cancel = (cancel_res.cancelled,) if cancel_res.cancelled is not None else ()
        return ReplaceResult(
            accepted=match_res.accepted,
            old_order_id=old_order_id,
            new_order_id=new_order.client_order_id,
            preserved_priority=False,
            cancelled=prior_cancel + match_res.cancelled,
            match_result=match_res,
            reject_reason=match_res.reject_reason,
        )

    def resting_orders(self, agent_id: str | None = None) -> tuple[RestingOrder, ...]:
        """Return resting orders sorted deterministically by price-time priority."""
        all_levels: list[RestingOrder] = []
        for tick in sorted(self._bid_levels, reverse=True):
            all_levels.extend(self._bid_levels[tick].values())
        for tick in sorted(self._ask_levels):
            all_levels.extend(self._ask_levels[tick].values())
        if agent_id is None:
            return tuple(all_levels)
        return tuple(o for o in all_levels if o.agent_id == agent_id)

    def snapshot(self, ts_sim_ns: int, seq: int, depth: int = 3) -> BookSnapshot:
        """Return top-`depth` bid/ask depth snapshot."""
        bid_ticks = sorted(self._bid_qty, reverse=True)[:depth]
        ask_ticks = sorted(self._ask_qty)[:depth]
        bids = tuple(BookLevel(self.ticks_to_price(t), self._bid_qty[t]) for t in bid_ticks)
        asks = tuple(BookLevel(self.ticks_to_price(t), self._ask_qty[t]) for t in ask_ticks)
        return BookSnapshot(ts_sim_ns=ts_sim_ns, seq=seq, bids=bids, asks=asks)

    def state_repr(self) -> dict[str, object]:
        """Return canonical deterministic book state representation for hashing."""
        bids = [
            {
                "price": self.ticks_to_price(t),
                "orders": [
                    {"id": o.order_id, "agent": o.agent_id, "qty": o.remaining_qty, "seq": o.seq}
                    for o in self._bid_levels[t].values()
                ],
            }
            for t in sorted(self._bid_levels, reverse=True)
        ]
        asks = [
            {
                "price": self.ticks_to_price(t),
                "orders": [
                    {"id": o.order_id, "agent": o.agent_id, "qty": o.remaining_qty, "seq": o.seq}
                    for o in self._ask_levels[t].values()
                ],
            }
            for t in sorted(self._ask_levels)
        ]
        return {"bids": bids, "asks": asks}
