"""Latency arbitrageur adversary sniping stale quotes after fundamental jumps."""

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


class LatencyArbConfig(BaseModel):
    """Validated parameters for `LatencyArbitrageur`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    latency_us_median: float = Field(default=35.0, gt=0.0)
    jump_threshold_ticks: float = Field(default=1.5, ge=0.0)
    edge_ticks: float = Field(default=1.25, ge=0.0)
    snipe_lots: int = Field(default=8, ge=1)
    max_inventory: int = Field(default=300, ge=1)
    dislocation_ticks: float = Field(default=6.0, ge=1.0)


class LatencyArbitrageur(BaseAgent):
    """Fast sniper attacking quotes left stale after fundamental jumps."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        config: LatencyArbConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config or LatencyArbConfig()

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        """Snipe stale touch orders whenever a jump or fundamental dislocation occurs."""
        if oracle is None:
            return []
        edge = self.config.edge_ticks * view.tick_size
        qty = self.config.snipe_lots * view.lot_size
        fv = oracle.fundamental_price

        buy_arb = view.best_ask is not None and fv >= view.best_ask + edge
        sell_arb = view.best_bid is not None and fv <= view.best_bid - edge
        if (
            not buy_arb
            and not sell_arb
            and abs(oracle.recent_jump_ticks) < self.config.jump_threshold_ticks
        ):
            return []

        if buy_arb and view.best_ask is not None:
            price = snap_ask(max(fv, view.best_ask + view.tick_size), view.tick_size)
            return [
                SubmitAction(
                    self.make_order(
                        side=Side.BUY,
                        price=price,
                        qty=qty,
                        order_type=OrderType.IOC,
                        ts_sim_ns=ts_ns,
                    )
                )
            ]
        if sell_arb and view.best_bid is not None:
            price = snap_bid(
                max(view.tick_size, min(fv, view.best_bid - view.tick_size)), view.tick_size
            )
            return [
                SubmitAction(
                    self.make_order(
                        side=Side.SELL,
                        price=price,
                        qty=qty,
                        order_type=OrderType.IOC,
                        ts_sim_ns=ts_ns,
                    )
                )
            ]
        return []
