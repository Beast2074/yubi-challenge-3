"""Simulation gateway adapting `Arena` matching engine to `ExchangeGateway`."""

from __future__ import annotations

from aegis.core.types import EventKind, MarketEvent, Order
from aegis.exchange.engine import Arena
from aegis.exchange.models import RestingOrder


class SimGateway:
    """Deterministic `ExchangeGateway` backed directly by an `Arena` instance."""

    def __init__(self, arena: Arena, agent_id: str) -> None:
        self._arena = arena
        self._agent_id = agent_id
        self._inbox: list[MarketEvent] = []
        self._seq: int = 0
        self._last_md_ns: int = 0

    @property
    def agent_id(self) -> str:
        """Participant identifier registered with the simulator."""
        return self._agent_id

    def push_market_event(self, event: MarketEvent) -> None:
        """Buffer an incoming exchange/market event for the agent's next `poll_events`."""
        if event.kind in {EventKind.BOOK_SNAPSHOT, EventKind.BOOK_DELTA, EventKind.TRADE}:
            self._last_md_ns = max(self._last_md_ns, event.ts_sim_ns)
        self._inbox.append(event)

    def push_snapshot(self, depth: int = 3) -> MarketEvent:
        """Emit current causal L3 snapshot from `Arena.book` into inbox."""
        now_ns = self._arena.clock.now_ns()
        self._seq += 1
        snap = self._arena.book.snapshot(ts_sim_ns=now_ns, seq=self._seq, depth=depth)
        ev = MarketEvent(
            kind=EventKind.BOOK_SNAPSHOT,
            seq=self._seq,
            ts_sim_ns=now_ns,
            payload=snap,
        )
        self._last_md_ns = max(self._last_md_ns, now_ns)
        self._inbox.append(ev)
        return ev

    def is_connected(self, ts_sim_ns: int | None = None) -> bool:
        del ts_sim_ns
        return True

    def last_market_data_ns(self) -> int:
        return self._last_md_ns

    def submit(self, order: Order) -> bool:
        self._arena.schedule_submit(order)
        self._seq += 1
        self._inbox.append(
            MarketEvent(
                kind=EventKind.ORDER_ACK,
                seq=self._seq,
                ts_sim_ns=order.ts_sim_ns,
                payload=order,
            )
        )
        return True

    def cancel(self, order_id: str, ts_sim_ns: int) -> bool:
        self._arena.schedule_cancel(self._agent_id, order_id, ts_sim_ns)
        return True

    def replace(self, old_order_id: str, new_order: Order) -> bool:
        self._arena.schedule_replace(old_order_id, new_order)
        return True

    def cancel_all(self, ts_sim_ns: int) -> int:
        resting = self.query_open_orders()
        for o in resting:
            self._arena.schedule_cancel(self._agent_id, o.order_id, ts_sim_ns)
        return len(resting)

    def poll_events(self, ts_sim_ns: int | None = None) -> list[MarketEvent]:
        del ts_sim_ns
        out = self._inbox
        self._inbox = []
        return out

    def query_open_orders(self) -> tuple[RestingOrder, ...]:
        return self._arena.book.resting_orders(self._agent_id)
