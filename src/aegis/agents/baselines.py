"""Baseline and rival market-making agents (SymmetricMM, FixedASMM, PennyJumper)."""

from __future__ import annotations

import math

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


class SymmetricMMConfig(BaseModel):
    """Parameters for A0 symmetric fixed-spread market maker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    half_spread_ticks: int = Field(default=2, ge=1)
    quote_lots: int = Field(default=2, ge=1)
    q_max: int = Field(default=50, ge=1)


class FixedASMMConfig(BaseModel):
    """Parameters for A1 fixed-parameter Avellaneda-Stoikov market maker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gamma: float = Field(default=0.1, gt=0.0)
    sigma_sec: float = Field(default=0.015 / math.sqrt(23_400.0), gt=0.0)
    k: float = Field(default=1.5, gt=0.0)
    tau_s: float = Field(default=10.0, gt=0.0)
    quote_lots: int = Field(default=2, ge=1)
    q_max: int = Field(default=50, ge=1)


class PennyJumperConfig(BaseModel):
    """Parameters for PennyJumper rival improving best touch by 1 tick."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_spread_ticks: int = Field(default=3, ge=2)
    quote_lots: int = Field(default=1, ge=1)
    q_max: int = Field(default=30, ge=1)


def _requote_pair(
    agent: BaseAgent,
    ts_ns: int,
    view: PublicMarketView,
    bid_price: float | None,
    ask_price: float | None,
    quote_lots: int,
    q_max: int,
) -> list[AgentAction]:
    """Cancel existing resting orders and emit inventory-bounded two-sided POST_ONLY quotes."""
    actions: list[AgentAction] = [CancelAction(order_id=o.order_id) for o in view.resting_orders]
    qty = quote_lots * view.lot_size
    if bid_price is not None and view.inventory + qty <= q_max:
        actions.append(
            SubmitAction(
                agent.make_order(
                    side=Side.BUY,
                    price=bid_price,
                    qty=qty,
                    order_type=OrderType.LIMIT,
                    ts_sim_ns=ts_ns,
                )
            )
        )
    if ask_price is not None and view.inventory - qty >= -q_max:
        actions.append(
            SubmitAction(
                agent.make_order(
                    side=Side.SELL,
                    price=ask_price,
                    qty=qty,
                    order_type=OrderType.LIMIT,
                    ts_sim_ns=ts_ns,
                )
            )
        )
    return actions


class SymmetricMM(BaseAgent):
    """A0 naive symmetric fixed-spread market maker."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        config: SymmetricMMConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config or SymmetricMMConfig()

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        del oracle
        mid = view.mid_price if view.mid_price is not None else view.last_mid_price
        hs = self.config.half_spread_ticks * view.tick_size
        bid = snap_bid(max(view.tick_size, mid - hs), view.tick_size)
        ask = snap_ask(mid + hs, view.tick_size)
        if bid >= ask:
            ask = snap_ask(bid + view.tick_size, view.tick_size)
        return _requote_pair(self, ts_ns, view, bid, ask, self.config.quote_lots, self.config.q_max)


class FixedASMM(BaseAgent):
    """A1 fixed-parameter Avellaneda-Stoikov market maker."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        config: FixedASMMConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config or FixedASMMConfig()

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        del oracle
        s_hat = view.mid_price if view.mid_price is not None else view.last_mid_price
        c = self.config
        var_t = (c.sigma_sec * s_hat) ** 2 * c.tau_s
        r = s_hat - view.inventory * c.gamma * var_t
        total_spread = c.gamma * var_t + (2.0 / c.gamma) * math.log(1.0 + c.gamma / c.k)
        half = 0.5 * total_spread
        bid = snap_bid(max(view.tick_size, r - half), view.tick_size)
        ask = snap_ask(r + half, view.tick_size)
        if bid >= ask:
            ask = snap_ask(bid + view.tick_size, view.tick_size)
        return _requote_pair(self, ts_ns, view, bid, ask, c.quote_lots, c.q_max)


class PennyJumper(BaseAgent):
    """Rival market maker that improves existing best bid/ask by one tick when wide."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        config: PennyJumperConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config or PennyJumperConfig()

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        del oracle
        if view.best_bid is None or view.best_ask is None:
            return []
        spread_ticks = round((view.best_ask - view.best_bid) / view.tick_size)
        if spread_ticks < self.config.min_spread_ticks:
            return []
        bid = snap_bid(view.best_bid + view.tick_size, view.tick_size)
        ask = snap_ask(view.best_ask - view.tick_size, view.tick_size)
        if bid >= ask:
            return []
        return _requote_pair(self, ts_ns, view, bid, ask, self.config.quote_lots, self.config.q_max)
