"""Simplest obviously-correct reference matching engine using plain Python lists.

Intentionally shares zero matching logic or data structures with `aegis.exchange.book`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from aegis.core.types import Fill, Order, OrderType, Side


@dataclass
class RefRestingOrder:
    """Plain resting order stored in unsorted Python lists."""

    order_id: str
    agent_id: str
    side: Side
    price_ticks: int
    price: float
    remaining_qty: int
    seq: int
    ts_sim_ns: int


class ReferenceBook:
    """Naive O(N log N) reference matching engine backed solely by plain lists."""

    def __init__(
        self,
        *,
        tick_size: float = 0.01,
        lot_size: int = 1,
        maker_rebate_per_share: float = 0.001,
        taker_fee_per_share: float = 0.002,
    ) -> None:
        self.tick_size = float(tick_size)
        self.lot_size = int(lot_size)
        self.maker_rebate_per_share = float(maker_rebate_per_share)
        self.taker_fee_per_share = float(taker_fee_per_share)
        self.bids: list[RefRestingOrder] = []
        self.asks: list[RefRestingOrder] = []
        self.seen_ids: set[str] = set()
        self.seq = 0
        self.trade_seq = 0

    def _to_ticks(self, price: float) -> int | None:
        if not math.isfinite(price) or price <= 0.0:
            return None
        ticks = round(price / self.tick_size)
        if ticks < 1 or abs(price - ticks * self.tick_size) > 1e-8 * max(1.0, abs(price)):
            return None
        return int(ticks)

    def _to_price(self, ticks: int) -> float:
        return round(ticks * self.tick_size, 10)

    def _sorted_bids(self) -> list[RefRestingOrder]:
        return sorted(self.bids, key=lambda o: (-o.price_ticks, o.seq))

    def _sorted_asks(self) -> list[RefRestingOrder]:
        return sorted(self.asks, key=lambda o: (o.price_ticks, o.seq))

    def best_bid_price(self) -> float | None:
        if not self.bids:
            return None
        return self._sorted_bids()[0].price

    def best_ask_price(self) -> float | None:
        if not self.asks:
            return None
        return self._sorted_asks()[0].price

    def _would_cross(self, side: Side, ticks: int) -> bool:
        if side == Side.BUY:
            asks = self._sorted_asks()
            return bool(asks) and ticks >= asks[0].price_ticks
        bids = self._sorted_bids()
        return bool(bids) and ticks <= bids[0].price_ticks

    def submit(self, order: Order) -> dict[str, object]:
        """Submit order against plain list book and return canonical result dict."""
        if order.client_order_id in self.seen_ids:
            return {
                "accepted": False,
                "resting": False,
                "fills": (),
                "reason": "duplicate_order_id",
            }
        if order.qty <= 0 or order.qty % self.lot_size != 0:
            return {"accepted": False, "resting": False, "fills": (), "reason": "invalid_qty"}
        ticks = self._to_ticks(order.price)
        if ticks is None:
            return {"accepted": False, "resting": False, "fills": (), "reason": "invalid_price"}
        self.seen_ids.add(order.client_order_id)

        if order.order_type == OrderType.POST_ONLY and self._would_cross(order.side, ticks):
            return {
                "accepted": False,
                "resting": False,
                "fills": (),
                "reason": "post_only_would_cross",
            }

        remaining = order.qty
        fills: list[Fill] = []
        while remaining > 0:
            opp_sorted = self._sorted_asks() if order.side == Side.BUY else self._sorted_bids()
            if not opp_sorted:
                break
            best = opp_sorted[0]
            if order.side == Side.BUY and ticks < best.price_ticks:
                break
            if order.side == Side.SELL and ticks > best.price_ticks:
                break
            if best.agent_id == order.agent_id:
                opp_list = self.asks if order.side == Side.BUY else self.bids
                opp_list.remove(best)
                continue

            trade_qty = min(remaining, best.remaining_qty)
            self.trade_seq += 1
            trd_id = self.trade_seq
            fills.append(
                Fill(
                    exec_id=f"trd-{trd_id}-T",
                    client_order_id=order.client_order_id,
                    agent_id=order.agent_id,
                    side=order.side,
                    price=best.price,
                    qty=trade_qty,
                    fee=round(self.taker_fee_per_share * trade_qty, 10),
                    ts_sim_ns=order.ts_sim_ns,
                    is_maker=False,
                )
            )
            fills.append(
                Fill(
                    exec_id=f"trd-{trd_id}-M",
                    client_order_id=best.order_id,
                    agent_id=best.agent_id,
                    side=best.side,
                    price=best.price,
                    qty=trade_qty,
                    fee=round(-self.maker_rebate_per_share * trade_qty, 10),
                    ts_sim_ns=order.ts_sim_ns,
                    is_maker=True,
                )
            )
            remaining -= trade_qty
            best.remaining_qty -= trade_qty
            if best.remaining_qty == 0:
                opp_list = self.asks if order.side == Side.BUY else self.bids
                opp_list.remove(best)

        resting = False
        if remaining > 0 and order.order_type in (OrderType.LIMIT, OrderType.POST_ONLY):
            self.seq += 1
            node = RefRestingOrder(
                order_id=order.client_order_id,
                agent_id=order.agent_id,
                side=order.side,
                price_ticks=ticks,
                price=self._to_price(ticks),
                remaining_qty=remaining,
                seq=self.seq,
                ts_sim_ns=order.ts_sim_ns,
            )
            (self.bids if order.side == Side.BUY else self.asks).append(node)
            resting = True

        return {"accepted": True, "resting": resting, "fills": tuple(fills), "reason": None}

    def _find_resting(self, order_id: str) -> RefRestingOrder | None:
        for order in self.bids + self.asks:
            if order.order_id == order_id:
                return order
        return None

    def cancel(self, order_id: str) -> bool:
        """Cancel resting order if present."""
        target = self._find_resting(order_id)
        if target is None:
            return False
        (self.bids if target.side == Side.BUY else self.asks).remove(target)
        return True

    def replace(self, old_order_id: str, new_order: Order) -> dict[str, object]:
        """Replace resting order using exact same priority/atomicity rules."""
        old = self._find_resting(old_order_id)
        if old is None:
            return {"accepted": False, "fills": (), "reason": "unknown_or_closed"}
        if new_order.agent_id != old.agent_id or new_order.side != old.side:
            return {"accepted": False, "fills": (), "reason": "immutable_agent_or_side"}
        if new_order.client_order_id in self.seen_ids:
            return {"accepted": False, "fills": (), "reason": "duplicate_order_id"}
        if new_order.qty <= 0 or new_order.qty % self.lot_size != 0:
            return {"accepted": False, "fills": (), "reason": "invalid_qty"}
        ticks = self._to_ticks(new_order.price)
        if ticks is None:
            return {"accepted": False, "fills": (), "reason": "invalid_price"}

        if (
            new_order.order_type in (OrderType.LIMIT, OrderType.POST_ONLY)
            and ticks == old.price_ticks
            and new_order.qty <= old.remaining_qty
        ):
            self.seen_ids.add(new_order.client_order_id)
            old.order_id = new_order.client_order_id
            old.remaining_qty = new_order.qty
            old.ts_sim_ns = new_order.ts_sim_ns
            return {"accepted": True, "fills": (), "reason": None}

        if new_order.order_type == OrderType.POST_ONLY and self._would_cross(new_order.side, ticks):
            return {"accepted": False, "fills": (), "reason": "post_only_would_cross"}

        self.cancel(old_order_id)
        res = self.submit(new_order)
        return {"accepted": res["accepted"], "fills": res["fills"], "reason": res["reason"]}

    def resting_snapshot(self) -> list[tuple[str, str, Side, float, int]]:
        """Return canonically ordered list of resting orders."""
        ordered = self._sorted_bids() + self._sorted_asks()
        return [(o.order_id, o.agent_id, o.side, o.price, o.remaining_qty) for o in ordered]
