"""Order lifecycle states, transition table, and reconciliation types for `OrderFSM`."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from aegis.core.types import Order


class OrderState(StrEnum):
    """Canonical lifecycle state of an order managed by the OMS."""

    PENDING_NEW = "PENDING_NEW"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    PENDING_CANCEL = "PENDING_CANCEL"
    PENDING_REPLACE = "PENDING_REPLACE"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


TERMINAL_STATES: frozenset[OrderState] = frozenset(
    {
        OrderState.FILLED,
        OrderState.CANCELLED,
        OrderState.REJECTED,
        OrderState.EXPIRED,
    }
)

ACTIVE_STATES: frozenset[OrderState] = frozenset(
    {
        OrderState.PENDING_NEW,
        OrderState.OPEN,
        OrderState.PARTIALLY_FILLED,
        OrderState.PENDING_CANCEL,
        OrderState.PENDING_REPLACE,
    }
)

ALLOWED_TRANSITIONS: dict[OrderState, frozenset[OrderState]] = {
    OrderState.PENDING_NEW: frozenset(
        {
            OrderState.OPEN,
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.PENDING_CANCEL,
            OrderState.CANCELLED,
            OrderState.REJECTED,
            OrderState.EXPIRED,
        }
    ),
    OrderState.OPEN: frozenset(
        {
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.PENDING_CANCEL,
            OrderState.PENDING_REPLACE,
            OrderState.CANCELLED,
            OrderState.EXPIRED,
        }
    ),
    OrderState.PARTIALLY_FILLED: frozenset(
        {
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.PENDING_CANCEL,
            OrderState.PENDING_REPLACE,
            OrderState.CANCELLED,
            OrderState.EXPIRED,
        }
    ),
    OrderState.PENDING_CANCEL: frozenset(
        {
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.CANCELLED,
            OrderState.EXPIRED,
        }
    ),
    OrderState.PENDING_REPLACE: frozenset(
        {
            OrderState.OPEN,
            OrderState.PARTIALLY_FILLED,
            OrderState.FILLED,
            OrderState.CANCELLED,
            OrderState.REJECTED,
            OrderState.EXPIRED,
        }
    ),
    OrderState.FILLED: frozenset(),
    OrderState.CANCELLED: frozenset(),
    OrderState.REJECTED: frozenset(),
    OrderState.EXPIRED: frozenset(),
}


@dataclass(frozen=True, slots=True)
class ManagedOrder:
    """Tracked OMS state for one `client_order_id`."""

    order: Order
    state: OrderState
    filled_qty: int
    remaining_qty: int
    created_ns: int
    updated_ns: int
    reject_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """Summary of reconciling local OMS open orders against exchange truth."""

    matched_open_ids: tuple[str, ...]
    ghost_expired_ids: tuple[str, ...]
    orphan_exchange_ids: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return True iff no unresolved discrepancy exists after grace handling."""
        return not self.orphan_exchange_ids
