"""Momentum-ignition adversary: bursts same-side sweeps then reverses."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from aegis.agents.base import (
    AgentAction,
    BaseAgent,
    OracleView,
    PublicMarketView,
    SubmitAction,
    snap_ask,
    snap_bid,
)
from aegis.core.types import OrderType, Side


class MomentumIgnitionConfig(BaseModel):
    """Validated parameters for `MomentumIgnition`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ignition_prob_per_step: float = Field(default=0.05, ge=0.0, le=1.0)
    burst_orders: int = Field(default=5, ge=1)
    burst_lots: int = Field(default=5, ge=1)
    walk_ticks: int = Field(default=6, ge=1)
    hold_steps: int = Field(default=12, ge=0)
    max_inventory: int = Field(default=150, ge=1)


class MomentumIgnition(BaseAgent):
    """Fires a same-side aggressive burst to induce adverse MM skew, then reverses."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        config: MomentumIgnitionConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config or MomentumIgnitionConfig()
        self._phase: str = "IDLE"
        self._direction: Side = Side.BUY
        self._remaining_steps: int = 0
        self._accumulated: int = 0

    def _fire_aggressive(
        self, ts_ns: int, view: PublicMarketView, side: Side, qty: int
    ) -> list[AgentAction]:
        walk = self.config.walk_ticks * view.tick_size
        if side == Side.BUY and view.best_ask is not None:
            price = snap_ask(view.best_ask + walk, view.tick_size)
        elif side == Side.SELL and view.best_bid is not None:
            price = snap_bid(max(view.tick_size, view.best_bid - walk), view.tick_size)
        else:
            return []
        return [
            SubmitAction(
                self.make_order(
                    side=side,
                    price=price,
                    qty=qty,
                    order_type=OrderType.IOC,
                    ts_sim_ns=ts_ns,
                )
            )
        ]

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        """Advance ignition burst -> hold -> reversal state machine."""
        del oracle
        if self._phase == "IDLE":
            if float(self.rng.uniform()) >= self.config.ignition_prob_per_step:
                return []
            self._direction = Side.BUY if float(self.rng.uniform()) < 0.5 else Side.SELL
            self._phase = "IGNITE"
            self._remaining_steps = self.config.burst_orders
            self._accumulated = 0

        if self._phase == "IGNITE":
            qty = self.config.burst_lots * view.lot_size
            self._remaining_steps -= 1
            self._accumulated += qty
            if self._remaining_steps <= 0:
                self._phase = "HOLD" if self.config.hold_steps > 0 else "REVERSE"
                self._remaining_steps = self.config.hold_steps
            return self._fire_aggressive(ts_ns, view, self._direction, qty)

        if self._phase == "HOLD":
            self._remaining_steps -= 1
            if self._remaining_steps <= 0:
                self._phase = "REVERSE"
            return []

        # REVERSE: trade against the displaced book
        rev_side = Side.SELL if self._direction == Side.BUY else Side.BUY
        rev_qty = max(view.lot_size, self._accumulated)
        self._phase = "IDLE"
        self._accumulated = 0
        return self._fire_aggressive(ts_ns, view, rev_side, rev_qty)
