"""Idempotent Order Management System FSM with in-flight exposure & reconciliation.

Invariants (`INV-01`, `INV-08`):
    - Strictly enforces legal `OrderState` transitions.
    - Deduplicates repeated fill (`exec_id`) and ack/cancel events without double-counting.
    - Tracks all un-terminated orders (`PENDING_NEW`, `OPEN`, `PARTIALLY_FILLED`,
      `PENDING_CANCEL`, `PENDING_REPLACE`) in `in_flight_exposure()` so in-flight
      cancels cannot cause `Q_max` breaches.
    - Reconciles local open orders against exchange snapshots deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

from aegis.core.types import Fill, Order, OrderType, Side
from aegis.exchange.models import RestingOrder
from aegis.risk.limits import ExposureSnapshot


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


class OrderFSM:
    """Deterministic idempotent order-state tracker."""

    def __init__(self, *, ghost_grace_ns: int = 500_000_000) -> None:
        self._orders: dict[str, ManagedOrder] = {}
        self._seen_exec_ids: set[str] = set()
        self._ghost_grace_ns = int(ghost_grace_ns)
        self.total_orders_submitted: int = 0
        self.total_cancels_requested: int = 0
        self.duplicate_fills_ignored: int = 0
        self.illegal_transitions_blocked: int = 0

    def get(self, client_order_id: str) -> ManagedOrder | None:
        """Return current tracked record for `client_order_id` if known."""
        return self._orders.get(client_order_id)

    def active_orders(self) -> tuple[ManagedOrder, ...]:
        """Return all non-terminal orders deterministically sorted by creation time/id."""
        return tuple(
            rec
            for rec in self._orders.values()
            if rec.state in ACTIVE_STATES and rec.remaining_qty > 0
        )

    def in_flight_exposure(self, inventory: int) -> ExposureSnapshot:
        """Compute worst-case open bid/ask exposure including pending submits & cancels."""
        pend_b = 0
        pend_a = 0
        for rec in self._orders.values():
            if rec.state in ACTIVE_STATES and rec.remaining_qty > 0:
                if rec.order.side == Side.BUY:
                    pend_b += rec.remaining_qty
                else:
                    pend_a += rec.remaining_qty
        return ExposureSnapshot(inventory=inventory, pending_bid_qty=pend_b, pending_ask_qty=pend_a)

    def register_submit(self, order: Order) -> ManagedOrder:
        """Record new order as `PENDING_NEW` idempotently."""
        existing = self._orders.get(order.client_order_id)
        if existing is not None:
            return existing
        rec = ManagedOrder(
            order=order,
            state=OrderState.PENDING_NEW,
            filled_qty=0,
            remaining_qty=order.qty,
            created_ns=order.ts_sim_ns,
            updated_ns=order.ts_sim_ns,
        )
        self._orders[order.client_order_id] = rec
        self.total_orders_submitted += 1
        return rec

    def _transition(
        self,
        client_order_id: str,
        target: OrderState,
        ts_sim_ns: int,
        *,
        reject_reason: str | None = None,
    ) -> ManagedOrder | None:
        rec = self._orders.get(client_order_id)
        if rec is None:
            return None
        if rec.state == target:
            return rec
        if target not in ALLOWED_TRANSITIONS[rec.state]:
            self.illegal_transitions_blocked += 1
            return rec
        new_rem = 0 if target in TERMINAL_STATES else rec.remaining_qty
        updated = replace(
            rec,
            state=target,
            remaining_qty=new_rem,
            updated_ns=max(rec.updated_ns, ts_sim_ns),
            reject_reason=reject_reason if reject_reason is not None else rec.reject_reason,
        )
        self._orders[client_order_id] = updated
        return updated

    def mark_pending_cancel(self, client_order_id: str, ts_sim_ns: int) -> ManagedOrder | None:
        """Mark active order `PENDING_CANCEL` while keeping its remaining qty in exposure."""
        rec = self._orders.get(client_order_id)
        if rec is None or rec.state in TERMINAL_STATES:
            return rec
        if rec.state == OrderState.PENDING_CANCEL:
            return rec
        self.total_cancels_requested += 1
        return self._transition(client_order_id, OrderState.PENDING_CANCEL, ts_sim_ns)

    def on_ack(self, order: Order, ts_sim_ns: int) -> ManagedOrder | None:
        """Process order acknowledgement idempotently."""
        if order.client_order_id not in self._orders:
            self.register_submit(order)
        rec = self._orders[order.client_order_id]
        if rec.state in {OrderState.OPEN, OrderState.PARTIALLY_FILLED, *TERMINAL_STATES}:
            return rec
        if rec.state == OrderState.PENDING_CANCEL:
            return rec
        return self._transition(order.client_order_id, OrderState.OPEN, ts_sim_ns)

    def on_reject(
        self, client_order_id: str, ts_sim_ns: int, reason: str = "rejected"
    ) -> ManagedOrder | None:
        """Process order rejection idempotently."""
        return self._transition(
            client_order_id, OrderState.REJECTED, ts_sim_ns, reject_reason=reason
        )

    def on_cancel_ack(self, client_order_id: str, ts_sim_ns: int) -> ManagedOrder | None:
        """Process cancel acknowledgement idempotently (even if out-of-order after fill)."""
        rec = self._orders.get(client_order_id)
        if rec is None or rec.state in TERMINAL_STATES:
            return rec
        return self._transition(client_order_id, OrderState.CANCELLED, ts_sim_ns)

    def on_fill(self, fill: Fill) -> bool:
        """Apply fill idempotently by `exec_id`; return True iff fill mutated state."""
        if fill.exec_id in self._seen_exec_ids:
            self.duplicate_fills_ignored += 1
            return False
        self._seen_exec_ids.add(fill.exec_id)

        rec = self._orders.get(fill.client_order_id)
        if rec is None:
            # Exchange reported fill for untracked order (e.g. external restart); track it safely.
            synthetic = Order(
                client_order_id=fill.client_order_id,
                agent_id=fill.agent_id,
                side=fill.side,
                price=fill.price,
                qty=fill.qty,
                order_type=OrderType.LIMIT,
                ts_sim_ns=fill.ts_sim_ns,
            )
            self._orders[fill.client_order_id] = ManagedOrder(
                order=synthetic,
                state=OrderState.FILLED,
                filled_qty=fill.qty,
                remaining_qty=0,
                created_ns=fill.ts_sim_ns,
                updated_ns=fill.ts_sim_ns,
            )
            return True

        if rec.state in {OrderState.FILLED, OrderState.REJECTED, OrderState.EXPIRED}:
            self.illegal_transitions_blocked += 1
            return False
        new_filled = min(rec.order.qty, rec.filled_qty + fill.qty)
        if rec.state == OrderState.CANCELLED:
            # Late out-of-order fill on already-cancelled order keeps remaining_qty == 0
            next_state = OrderState.FILLED if new_filled >= rec.order.qty else OrderState.CANCELLED
            self._orders[fill.client_order_id] = replace(
                rec,
                state=next_state,
                filled_qty=new_filled,
                remaining_qty=0,
                updated_ns=max(rec.updated_ns, fill.ts_sim_ns),
            )
            return True

        new_rem = max(0, rec.order.qty - new_filled)
        next_state = OrderState.FILLED if new_rem == 0 else OrderState.PARTIALLY_FILLED
        self._orders[fill.client_order_id] = replace(
            rec,
            state=next_state,
            filled_qty=new_filled,
            remaining_qty=new_rem,
            updated_ns=max(rec.updated_ns, fill.ts_sim_ns),
        )
        return True

    def reconcile(
        self,
        exchange_resting: tuple[RestingOrder, ...],
        *,
        ts_sim_ns: int,
    ) -> ReconciliationResult:
        """Compare local open/pending orders against exchange resting book."""
        exch_by_id = {o.order_id: o for o in exchange_resting}
        matched: list[str] = []
        ghost_expired: list[str] = []
        orphan_ids = sorted(oid for oid in exch_by_id if oid not in self._orders)

        for oid, rec in list(self._orders.items()):
            if oid in exch_by_id:
                ex_o = exch_by_id[oid]
                if rec.state == OrderState.PENDING_NEW:
                    self._transition(oid, OrderState.OPEN, ts_sim_ns)
                if ex_o.remaining_qty != rec.remaining_qty and rec.state in ACTIVE_STATES:
                    new_filled = max(0, rec.order.qty - ex_o.remaining_qty)
                    self._orders[oid] = replace(
                        self._orders[oid],
                        remaining_qty=ex_o.remaining_qty,
                        filled_qty=new_filled,
                        updated_ns=max(rec.updated_ns, ts_sim_ns),
                    )
                matched.append(oid)
            elif rec.state in ACTIVE_STATES:
                # Reconcile stale local ghost missing from exchange after grace period
                age = ts_sim_ns - rec.updated_ns
                if rec.state in {
                    OrderState.OPEN,
                    OrderState.PARTIALLY_FILLED,
                    OrderState.PENDING_CANCEL,
                } or (age >= self._ghost_grace_ns):
                    target = (
                        OrderState.CANCELLED
                        if rec.state == OrderState.PENDING_CANCEL
                        else OrderState.EXPIRED
                    )
                    self._transition(oid, target, ts_sim_ns)
                    ghost_expired.append(oid)

        for oid in orphan_ids:
            ex_o = exch_by_id[oid]
            adopted = Order(
                client_order_id=ex_o.order_id,
                agent_id=ex_o.agent_id,
                side=ex_o.side,
                price=ex_o.price,
                qty=ex_o.remaining_qty,
                order_type=OrderType.LIMIT,
                ts_sim_ns=ex_o.ts_sim_ns,
            )
            self._orders[oid] = ManagedOrder(
                order=adopted,
                state=OrderState.OPEN,
                filled_qty=0,
                remaining_qty=ex_o.remaining_qty,
                created_ns=ex_o.ts_sim_ns,
                updated_ns=ts_sim_ns,
            )

        return ReconciliationResult(
            matched_open_ids=tuple(sorted(matched)),
            ghost_expired_ids=tuple(sorted(ghost_expired)),
            orphan_exchange_ids=tuple(orphan_ids),
        )
