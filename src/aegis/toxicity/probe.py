"""Runtime-safe neutral quoting probe recording causal quote-placement features."""

from __future__ import annotations

from collections import deque

import numpy as np

from aegis.agents.base import (
    AgentAction,
    BaseAgent,
    CancelAction,
    OracleView,
    PublicMarketView,
    SubmitAction,
    snap_ask,
    snap_bid,
)
from aegis.core.types import Fill, OrderType, Side
from aegis.strategy.features import FeatureTracker, FeatureVector
from aegis.strategy.policy import AegisPolicy


class ProbeRecorderAgent(BaseAgent):
    """Neutral quoting probe recording exact quote-placement features per order ID."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        *,
        tick_size: float,
        policy: AegisPolicy | None = None,
        half_spread_ticks: int = 2,
        horizon_ns: int = 1_000_000_000,
    ) -> None:
        super().__init__(agent_id, rng)
        self.tick_size = tick_size
        self.policy = policy
        self.features = FeatureTracker(tick_size=tick_size)
        self.half_spread_ticks = half_spread_ticks
        self.horizon_ns = horizon_ns
        self.quote_features_by_oid: dict[str, tuple[FeatureVector, float]] = {}
        self._pending_probe_fills: deque[tuple[int, Side, float]] = deque(maxlen=512)

    def on_trade(self, trade: Fill) -> None:
        self.features.on_trade(
            ts_sim_ns=trade.ts_sim_ns, side=trade.side, price=trade.price, qty=trade.qty
        )
        if self.policy is not None:
            self.policy.observe_trade(
                ts_sim_ns=trade.ts_sim_ns, side=trade.side, price=trade.price, qty=trade.qty
            )

    def on_fill(self, fill: Fill) -> None:
        if self.policy is not None:
            self.policy.observe_own_fill(fill)
        else:
            self._pending_probe_fills.append(
                (fill.ts_sim_ns + self.horizon_ns, fill.side, fill.price)
            )

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        del oracle
        ref_mid = view.mid_price if view.mid_price is not None else view.last_mid_price
        dec = None
        if self.policy is not None:
            dec = self.policy.decide(view.snapshot, inventory=view.inventory)
            fv = dec.features
            bid_p, ask_p = dec.quote.bid_price, dec.quote.ask_price
            bid_q, ask_q = dec.quote.bid_qty, dec.quote.ask_qty
            if bid_p is not None and view.best_ask is not None and bid_p >= view.best_ask - 1e-9:
                bid_p = snap_bid(
                    max(view.tick_size, view.best_ask - view.tick_size), view.tick_size
                )
            if ask_p is not None and view.best_bid is not None and ask_p <= view.best_bid + 1e-9:
                ask_p = snap_ask(view.best_bid + view.tick_size, view.tick_size)
        else:
            while self._pending_probe_fills and self._pending_probe_fills[0][0] <= ts_ns:
                _, p_side, p_px = self._pending_probe_fills.popleft()
                mo = (ref_mid - p_px) if p_side == Side.BUY else (p_px - ref_mid)
                self.features.on_matured_markout(side=p_side, markout=mo)
            self.features.on_book(view.snapshot)
            fv = self.features.snapshot_features(view.snapshot)
            hs = self.half_spread_ticks * view.tick_size
            bid_p = snap_bid(max(view.tick_size, ref_mid - hs), view.tick_size)
            ask_p = snap_ask(ref_mid + hs, view.tick_size)
            bid_q, ask_q = view.lot_size, view.lot_size

        actions: list[AgentAction] = [CancelAction(o.order_id) for o in view.resting_orders]
        if bid_p is not None and bid_q > 0 and view.inventory + bid_q <= 60:
            order = self.make_order(
                side=Side.BUY,
                price=bid_p,
                qty=bid_q,
                order_type=OrderType.POST_ONLY,
                ts_sim_ns=ts_ns,
            )
            self.quote_features_by_oid[order.client_order_id] = (fv, ref_mid)
            if self.policy is not None and dec is not None:
                self.policy.record_submitted_order(
                    client_order_id=order.client_order_id, side=Side.BUY, decision=dec
                )
            actions.append(SubmitAction(order))
        if ask_p is not None and ask_q > 0 and view.inventory - ask_q >= -60:
            order = self.make_order(
                side=Side.SELL,
                price=ask_p,
                qty=ask_q,
                order_type=OrderType.POST_ONLY,
                ts_sim_ns=ts_ns,
            )
            self.quote_features_by_oid[order.client_order_id] = (fv, ref_mid)
            if self.policy is not None and dec is not None:
                self.policy.record_submitted_order(
                    client_order_id=order.client_order_id, side=Side.SELL, decision=dec
                )
            actions.append(SubmitAction(order))
        return actions
