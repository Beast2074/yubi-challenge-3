"""Domain value types shared across exchange, strategy, risk, OMS, and gateway.

Invariants:
    - All types are immutable (`frozen=True`).
    - Timestamps are integer nanoseconds on the simulation clock (`ts_sim_ns >= 0`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Side(StrEnum):
    """Order or trade direction."""

    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    """Supported order execution semantics."""

    LIMIT = "LIMIT"
    IOC = "IOC"
    POST_ONLY = "POST_ONLY"


class KillSwitchState(StrEnum):
    """Risk governor operational state."""

    NORMAL = "NORMAL"
    DEFENSIVE = "DEFENSIVE"
    HALT = "HALT"


class EventKind(StrEnum):
    """Normalized market and execution event categories."""

    BOOK_SNAPSHOT = "BOOK_SNAPSHOT"
    BOOK_DELTA = "BOOK_DELTA"
    TRADE = "TRADE"
    ORDER_ACK = "ORDER_ACK"
    CANCEL_ACK = "CANCEL_ACK"
    REJECT = "REJECT"
    FILL = "FILL"
    HEARTBEAT = "HEARTBEAT"


@dataclass(frozen=True, slots=True)
class BookLevel:
    """Aggregated price level on one side of the limit order book."""

    price: float
    qty: int


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Top-of-book and L1-L3 depth snapshot."""

    ts_sim_ns: int
    seq: int
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]


@dataclass(frozen=True, slots=True)
class Order:
    """Order instruction routed through the OMS and gateway."""

    client_order_id: str
    agent_id: str
    side: Side
    price: float
    qty: int
    order_type: OrderType
    ts_sim_ns: int


@dataclass(frozen=True, slots=True)
class Fill:
    """Execution report emitted when a resting or aggressive order matches."""

    exec_id: str
    client_order_id: str
    agent_id: str
    side: Side
    price: float
    qty: int
    fee: float
    ts_sim_ns: int
    is_maker: bool


@dataclass(frozen=True, slots=True)
class Quote:
    """Two-sided quoting target emitted by the strategy policy."""

    bid_price: float | None
    bid_qty: int
    ask_price: float | None
    ask_qty: int
    ts_sim_ns: int


@dataclass(frozen=True, slots=True)
class MarketEvent:
    """Canonical event envelope delivered to agents and sequencers."""

    kind: EventKind
    seq: int
    ts_sim_ns: int
    payload: BookSnapshot | Fill | Order | None = None
