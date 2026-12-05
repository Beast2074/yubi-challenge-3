"""Informed and ToxicityCamouflage adversarial agents."""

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


class InformedTraderConfig(BaseModel):
    """Validated parameters for `InformedTrader`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lead_ms: float = Field(default=80.0, ge=0.0)
    edge_ticks: float = Field(default=1.5, ge=0.0)
    max_lots: int = Field(default=8, ge=1)
    aggressiveness: float = Field(default=1.0, ge=0.0, le=1.0)


class InformedTrader(BaseAgent):
    """Trades aggressively against stale quotes using lead knowledge of `V_{t + L}`."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        config: InformedTraderConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config or InformedTraderConfig()

    def _snipe_with_oracle(
        self, ts_ns: int, view: PublicMarketView, oracle: OracleView
    ) -> list[AgentAction]:
        if float(self.rng.uniform()) > self.config.aggressiveness:
            return []
        fv = oracle.lead_fundamental_price
        edge = self.config.edge_ticks * view.tick_size

        if view.best_ask is not None and fv >= view.best_ask + edge:
            qty = self.config.max_lots * view.lot_size
            price = snap_ask(fv, view.tick_size)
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
        if view.best_bid is not None and fv <= view.best_bid - edge:
            qty = self.config.max_lots * view.lot_size
            price = snap_bid(max(view.tick_size, fv), view.tick_size)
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

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        """Fire directional IOC snipe when lead fundamental exceeds touch + edge."""
        if oracle is None:
            return []
        return self._snipe_with_oracle(ts_ns, view, oracle)


class ToxicityCamouflageConfig(BaseModel):
    """Validated parameters for `ToxicityCamouflage`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    benign_window_s: float = Field(default=15.0, gt=0.0)
    toxic_window_s: float = Field(default=15.0, gt=0.0)
    benign_trade_prob: float = Field(default=0.30, ge=0.0, le=1.0)
    edge_ticks: float = Field(default=1.5, ge=0.0)
    max_lots: int = Field(default=6, ge=1)


class ToxicityCamouflage(BaseAgent):
    """Alternates benign symmetric flow and toxic informed bursts to poison slow models."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        config: ToxicityCamouflageConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config or ToxicityCamouflageConfig()
        self._informed_helper = InformedTrader(
            agent_id,
            rng,
            InformedTraderConfig(
                edge_ticks=self.config.edge_ticks,
                max_lots=self.config.max_lots,
                aggressiveness=1.0,
            ),
        )

    def is_toxic_phase(self, ts_ns: int) -> bool:
        """Return True during the active toxic burst phase of the cycle."""
        cycle_s = self.config.benign_window_s + self.config.toxic_window_s
        phase_s = (ts_ns / 1_000_000_000.0) % cycle_s
        return phase_s >= self.config.benign_window_s

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        """Emit benign flow in calm windows and informed snipes during toxic windows."""
        if self.is_toxic_phase(ts_ns) and oracle is not None:
            actions = self._informed_helper.on_step(ts_ns, view, oracle)
            self._oid_counter = self._informed_helper._oid_counter
            return actions

        if float(self.rng.uniform()) >= self.config.benign_trade_prob:
            return []
        side = Side.BUY if float(self.rng.uniform()) < 0.5 else Side.SELL
        qty = int(self.rng.integers(1, self.config.max_lots + 1)) * view.lot_size
        if side == Side.BUY and view.best_ask is not None:
            price = snap_ask(view.best_ask + view.tick_size, view.tick_size)
        elif side == Side.SELL and view.best_bid is not None:
            price = snap_bid(max(view.tick_size, view.best_bid - view.tick_size), view.tick_size)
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
