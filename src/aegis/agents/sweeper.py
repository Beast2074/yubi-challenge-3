"""Multi-level aggressive sweeper adversary."""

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


class SweeperConfig(BaseModel):
    """Validated parameters for `Sweeper`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sweep_prob: float = Field(default=0.35, ge=0.0, le=1.0)
    min_lots: int = Field(default=6, ge=1)
    max_lots: int = Field(default=16, ge=1)
    walk_ticks: int = Field(default=6, ge=1)
    edge_ticks: float = Field(default=1.5, ge=0.0)
    max_inventory: int = Field(default=200, ge=1)


class Sweeper(BaseAgent):
    """Sends large aggressive IOC orders walking multiple price levels."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        config: SweeperConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config or SweeperConfig()

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        """Fire a large IOC sweep walking `walk_ticks` past the opposite touch."""
        if float(self.rng.uniform()) >= self.config.sweep_prob:
            return []
        qty = int(self.rng.integers(self.config.min_lots, self.config.max_lots + 1)) * view.lot_size
        if oracle is not None and view.mid_price is not None:
            if (
                abs(oracle.fundamental_price - view.mid_price)
                < self.config.edge_ticks * view.tick_size
            ):
                return []
            side = Side.BUY if oracle.fundamental_price >= view.mid_price else Side.SELL
        else:
            side = Side.BUY if float(self.rng.uniform()) < 0.5 else Side.SELL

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
