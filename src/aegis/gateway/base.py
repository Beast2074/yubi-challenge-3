"""Abstract exchange gateway protocol and connection status types.

Design Note (ADR-004):
    The clean `ExchangeGateway` interface decouples execution/OMS logic from transport
    so live venue adapters could be added without changing strategy, risk, or OMS.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from aegis.core.types import MarketEvent, Order
from aegis.exchange.models import RestingOrder


@runtime_checkable
class ExchangeGateway(Protocol):
    """Protocol shared by `SimGateway`, `FaultInjectingGateway`, and `ReplayGateway`."""

    @property
    def agent_id(self) -> str:
        """Participant identifier bound to this gateway."""
        ...

    def is_connected(self, ts_sim_ns: int | None = None) -> bool:
        """Return True iff transport connectivity is healthy at `ts_sim_ns`."""
        ...

    def last_market_data_ns(self) -> int:
        """Return simulation timestamp of latest delivered market data snapshot."""
        ...

    def submit(self, order: Order) -> bool:
        """Send an order to the venue; return False if transport/gateway dropped or disconnected."""
        ...

    def cancel(self, order_id: str, ts_sim_ns: int) -> bool:
        """Send a single-order cancel; return False if dropped or disconnected."""
        ...

    def replace(self, old_order_id: str, new_order: Order) -> bool:
        """Send an atomic cancel/replace instruction."""
        ...

    def cancel_all(self, ts_sim_ns: int) -> int:
        """Request cancellation of all active resting orders; return count sent."""
        ...

    def poll_events(self, ts_sim_ns: int | None = None) -> list[MarketEvent]:
        """Drain buffered execution & market events visible up to `ts_sim_ns`."""
        ...

    def query_open_orders(self) -> tuple[RestingOrder, ...]:
        """Query venue-side resting orders for reconciliation."""
        ...
