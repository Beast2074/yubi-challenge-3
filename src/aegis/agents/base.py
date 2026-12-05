"""Base agent interface, action primitives, and causal vs. oracle market views."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from aegis.core.types import BookSnapshot, Fill, MarketEvent, Order, OrderType, Side
from aegis.exchange.models import RestingOrder


@dataclass(frozen=True, slots=True)
class SubmitAction:
    """Action requesting order submission."""

    order: Order


@dataclass(frozen=True, slots=True)
class CancelAction:
    """Action requesting cancellation of a resting order."""

    order_id: str


@dataclass(frozen=True, slots=True)
class ReplaceAction:
    """Action requesting atomic cancel/replace of an existing resting order."""

    old_order_id: str
    new_order: Order


AgentAction = SubmitAction | CancelAction | ReplaceAction


@dataclass(frozen=True, slots=True)
class PublicMarketView:
    """Strictly causal public market state visible to market makers and uninformed agents."""

    ts_sim_ns: int
    tick_size: float
    lot_size: int
    best_bid: float | None
    best_ask: float | None
    mid_price: float | None
    last_mid_price: float
    snapshot: BookSnapshot
    inventory: int
    cash: float
    resting_orders: tuple[RestingOrder, ...]


@dataclass(frozen=True, slots=True)
class OracleView:
    """Privileged fundamental information visible strictly to informed/arb adversaries."""

    fundamental_price: float
    lead_fundamental_price: float
    recent_jump_ticks: float


def snap_bid(price: float, tick_size: float) -> float:
    """Round a bid price down onto the tick grid."""
    ticks = max(1, math.floor(price / tick_size + 1e-12))
    return round(ticks * tick_size, 10)


def snap_ask(price: float, tick_size: float) -> float:
    """Round an ask price up onto the tick grid."""
    ticks = max(1, math.ceil(price / tick_size - 1e-12))
    return round(ticks * tick_size, 10)


class BaseAgent(ABC):
    """Abstract base class for market makers, noise flow, rivals, and adversaries."""

    def __init__(self, agent_id: str, rng: np.random.Generator) -> None:
        self.agent_id = agent_id
        self.rng = rng
        self._oid_counter = 0

    def next_order_id(self) -> str:
        """Generate a unique deterministic client_order_id for this agent."""
        self._oid_counter += 1
        return f"{self.agent_id}-{self._oid_counter}"

    def make_order(
        self,
        *,
        side: Side,
        price: float,
        qty: int,
        order_type: OrderType,
        ts_sim_ns: int,
    ) -> Order:
        """Construct an `Order` with an auto-incremented `client_order_id`."""
        return Order(
            client_order_id=self.next_order_id(),
            agent_id=self.agent_id,
            side=side,
            price=price,
            qty=qty,
            order_type=order_type,
            ts_sim_ns=ts_sim_ns,
        )

    def on_event(self, event: MarketEvent, view: PublicMarketView) -> list[AgentAction]:
        """React to a delivered market or fill event (default no-op)."""
        del event, view
        return []

    def on_fill(self, fill: Fill) -> None:
        """Observe own fill notification (default no-op)."""
        del fill

    def on_trade(self, trade: Fill) -> None:
        """Observe public trade notification from taker match (default no-op)."""
        del trade

    def on_reject(self, order: Order) -> None:
        """Observe exchange order rejection notification (default no-op)."""
        del order

    @abstractmethod
    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        """Produce scheduled actions at timestamp `ts_ns`."""
