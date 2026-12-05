"""Adapter bridging pure `AegisPolicy` strategy decisions onto `BaseAgent` execution."""

from __future__ import annotations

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
from aegis.strategy.policy import AegisPolicy, PolicyConfig, PolicyDecision


def _sync_side_orders(
    agent: BaseAgent,
    ts_ns: int,
    resting: tuple[object, ...],
    side: Side,
    target_price: float | None,
    target_qty: int,
    actions: list[AgentAction],
) -> None:
    """Keep matching resting order for queue priority; cancel/re-submit only on change."""
    from aegis.exchange.models import RestingOrder

    side_orders = [o for o in resting if isinstance(o, RestingOrder) and o.side == side]
    if target_price is None or target_qty <= 0:
        for o in side_orders:
            actions.append(CancelAction(order_id=o.order_id))
        return

    matched = False
    for o in side_orders:
        if not matched and abs(o.price - target_price) < 1e-9 and o.remaining_qty == target_qty:
            matched = True
        else:
            actions.append(CancelAction(order_id=o.order_id))

    if not matched:
        actions.append(
            SubmitAction(
                agent.make_order(
                    side=side,
                    price=target_price,
                    qty=target_qty,
                    order_type=OrderType.POST_ONLY,
                    ts_sim_ns=ts_ns,
                )
            )
        )


class PolicyAgent(BaseAgent):
    """Causal `BaseAgent` wrapper around `AegisPolicy` for simulation evaluation."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        policy_config: PolicyConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.policy = AegisPolicy(policy_config or PolicyConfig())
        self.last_decision: PolicyDecision | None = None
        self.decisions_count: int = 0

    def on_trade(self, trade: Fill) -> None:
        """Feed public aggressive trade tape into feature tracker."""
        self.policy.observe_trade(
            ts_sim_ns=trade.ts_sim_ns,
            side=trade.side,
            price=trade.price,
            qty=trade.qty,
        )

    def on_fill(self, fill: Fill) -> None:
        """Feed own execution report into online `(A, k)` intensity estimator."""
        self.policy.observe_own_fill(fill)

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        del oracle
        decision = self.policy.decide(view.snapshot, inventory=view.inventory)
        self.last_decision = decision
        self.decisions_count += 1

        bid_p = decision.quote.bid_price
        bid_q = decision.quote.bid_qty
        ask_p = decision.quote.ask_price
        ask_q = decision.quote.ask_qty

        # Passive post-only safety against current top-of-book
        if bid_p is not None and view.best_ask is not None and bid_p >= view.best_ask - 1e-9:
            if view.best_ask <= view.tick_size + 1e-12:
                bid_p = None
                bid_q = 0
            else:
                bid_p = snap_bid(view.best_ask - view.tick_size, view.tick_size)
        if ask_p is not None and view.best_bid is not None and ask_p <= view.best_bid + 1e-9:
            ask_p = snap_ask(view.best_bid + view.tick_size, view.tick_size)
        if bid_p is not None and ask_p is not None and bid_p >= ask_p - 1e-9:
            ask_p = snap_ask(bid_p + view.tick_size, view.tick_size)

        actions: list[AgentAction] = []
        _sync_side_orders(self, ts_ns, view.resting_orders, Side.BUY, bid_p, bid_q, actions)
        _sync_side_orders(self, ts_ns, view.resting_orders, Side.SELL, ask_p, ask_q, actions)
        return actions
