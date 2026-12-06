"""Uninformed noise-trader order flow agent."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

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
from aegis.core.types import OrderType, Side


class NoiseTraderConfig(BaseModel):
    """Validated parameters for `NoiseTrader`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passive_prob: float = Field(default=0.45, ge=0.0, le=1.0)
    max_lots: int = Field(default=2, ge=1)
    min_depth_ticks: int = Field(default=2, ge=1)
    max_depth_ticks: int = Field(default=6, ge=1)
    cancel_stale_after_ns: int = Field(default=1_500_000_000, ge=0)
    max_resting_orders: int = Field(default=10, ge=1)
    max_inventory: int = Field(default=150, ge=1)
    inv_skew: float = Field(default=0.35, ge=0.0, le=0.5)


class NoiseTrader(BaseAgent):
    """Symmetric uninformed trader supplying background depth and crossing spread flow."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        config: NoiseTraderConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config or NoiseTraderConfig()

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        """Cancel expired passive orders and emit one symmetric passive or aggressive order."""
        del oracle
        actions: list[AgentAction] = []
        stale = [
            o
            for o in view.resting_orders
            if ts_ns - o.ts_sim_ns >= self.config.cancel_stale_after_ns
        ]
        for o in stale:
            actions.append(CancelAction(order_id=o.order_id))

        live_count = len(view.resting_orders) - len(stale)
        inv_ratio = max(-1.0, min(1.0, view.inventory / self.config.max_inventory))
        buy_prob = max(0.05, min(0.95, 0.5 - self.config.inv_skew * inv_ratio))
        side = Side.BUY if float(self.rng.uniform()) < buy_prob else Side.SELL
        qty = int(self.rng.integers(1, self.config.max_lots + 1)) * view.lot_size
        if side == Side.BUY and view.inventory + qty > self.config.max_inventory:
            side = Side.SELL
        elif side == Side.SELL and view.inventory - qty < -self.config.max_inventory:
            side = Side.BUY
        ref_mid = view.mid_price if view.mid_price is not None else view.last_mid_price

        is_passive = float(self.rng.uniform()) < self.config.passive_prob
        if (
            is_passive
            or (side == Side.BUY and view.best_ask is None)
            or (side == Side.SELL and view.best_bid is None)
        ):
            if live_count >= self.config.max_resting_orders and view.resting_orders:
                oldest = min(view.resting_orders, key=lambda r: r.ts_sim_ns)
                if oldest.order_id not in {
                    a.order_id for a in actions if isinstance(a, CancelAction)
                }:
                    actions.append(CancelAction(order_id=oldest.order_id))
            depth = (
                int(self.rng.integers(self.config.min_depth_ticks, self.config.max_depth_ticks + 1))
                * view.tick_size
            )
            raw_p = ref_mid - depth if side == Side.BUY else ref_mid + depth
            price = (
                snap_bid(raw_p, view.tick_size)
                if side == Side.BUY
                else snap_ask(raw_p, view.tick_size)
            )
            actions.append(
                SubmitAction(
                    self.make_order(
                        side=side,
                        price=price,
                        qty=qty,
                        order_type=OrderType.LIMIT,
                        ts_sim_ns=ts_ns,
                    )
                )
            )
            return actions

        # Aggressive uninformed IOC market order crossing the prevailing touch
        if side == Side.BUY and view.best_ask is not None:
            price = snap_ask(view.best_ask, view.tick_size)
        elif side == Side.SELL and view.best_bid is not None:
            price = snap_bid(max(view.tick_size, view.best_bid), view.tick_size)
        else:
            return actions

        actions.append(
            SubmitAction(
                self.make_order(
                    side=side,
                    price=price,
                    qty=qty,
                    order_type=OrderType.IOC,
                    ts_sim_ns=ts_ns,
                )
            )
        )
        return actions
