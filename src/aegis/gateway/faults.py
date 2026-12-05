"""Deterministic PRNG-driven fault-injection gateway wrapper (INV-02, INV-08)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aegis.core.types import EventKind, Fill, MarketEvent, Order
from aegis.exchange.models import RestingOrder
from aegis.gateway.base import ExchangeGateway


@dataclass(frozen=True, slots=True)
class FaultConfig:
    """Probabilistic and scheduled fault scenarios driven strictly by seeded RNG & clock."""

    packet_drop_prob: float = 0.0
    duplicate_fill_prob: float = 0.0
    duplicate_ack_prob: float = 0.0
    out_of_order_prob: float = 0.0
    latency_spike_prob: float = 0.0
    latency_spike_ns: int = 50_000_000
    disconnect_windows_ns: tuple[tuple[int, int], ...] = ()
    stale_feed_windows_ns: tuple[tuple[int, int], ...] = ()


class FaultInjectingGateway:
    """Wraps any `ExchangeGateway` to inject deterministic transport/feed faults."""

    def __init__(
        self,
        inner: ExchangeGateway,
        rng: np.random.Generator,
        config: FaultConfig | None = None,
    ) -> None:
        self._inner = inner
        self._rng = rng
        self.config = config or FaultConfig()
        self._last_good_md_ns: int = inner.last_market_data_ns()
        self._delayed: list[tuple[int, MarketEvent]] = []
        self.injected_drops: int = 0
        self.injected_duplicates: int = 0
        self.injected_reorders: int = 0
        self.dropped_stale_feeds: int = 0

    @property
    def agent_id(self) -> str:
        """Wrapped gateway participant ID."""
        return self._inner.agent_id

    def _in_window(self, ts_sim_ns: int, windows: tuple[tuple[int, int], ...]) -> bool:
        return any(start <= ts_sim_ns < end for start, end in windows)

    def is_connected(self, ts_sim_ns: int | None = None) -> bool:
        if ts_sim_ns is not None and self._in_window(ts_sim_ns, self.config.disconnect_windows_ns):
            return False
        return self._inner.is_connected(ts_sim_ns)

    def last_market_data_ns(self) -> int:
        return self._last_good_md_ns

    def submit(self, order: Order) -> bool:
        if not self.is_connected(order.ts_sim_ns):
            self.injected_drops += 1
            return False
        if float(self._rng.uniform()) < self.config.packet_drop_prob:
            self.injected_drops += 1
            return False
        return self._inner.submit(order)

    def cancel(self, order_id: str, ts_sim_ns: int) -> bool:
        if not self.is_connected(ts_sim_ns):
            self.injected_drops += 1
            return False
        if float(self._rng.uniform()) < self.config.packet_drop_prob:
            self.injected_drops += 1
            return False
        return self._inner.cancel(order_id, ts_sim_ns)

    def replace(self, old_order_id: str, new_order: Order) -> bool:
        if not self.is_connected(new_order.ts_sim_ns):
            self.injected_drops += 1
            return False
        if float(self._rng.uniform()) < self.config.packet_drop_prob:
            self.injected_drops += 1
            return False
        return self._inner.replace(old_order_id, new_order)

    def cancel_all(self, ts_sim_ns: int) -> int:
        if not self.is_connected(ts_sim_ns):
            return 0
        return self._inner.cancel_all(ts_sim_ns)

    def poll_events(self, ts_sim_ns: int | None = None) -> list[MarketEvent]:
        now = 0 if ts_sim_ns is None else ts_sim_ns
        raw = self._inner.poll_events(ts_sim_ns)
        out: list[MarketEvent] = []

        # Release matured delayed events
        still_delayed: list[tuple[int, MarketEvent]] = []
        for release_ns, ev in self._delayed:
            if release_ns <= now:
                out.append(ev)
            else:
                still_delayed.append((release_ns, ev))
        self._delayed = still_delayed

        for ev in raw:
            if self._in_window(ev.ts_sim_ns, self.config.stale_feed_windows_ns) and ev.kind in {
                EventKind.BOOK_SNAPSHOT,
                EventKind.BOOK_DELTA,
                EventKind.TRADE,
            }:
                self.dropped_stale_feeds += 1
                continue

            if ev.kind in {EventKind.BOOK_SNAPSHOT, EventKind.BOOK_DELTA, EventKind.TRADE}:
                self._last_good_md_ns = max(self._last_good_md_ns, ev.ts_sim_ns)

            if (
                ev.kind in {EventKind.ORDER_ACK, EventKind.CANCEL_ACK, EventKind.FILL}
                and float(self._rng.uniform()) < self.config.latency_spike_prob
            ):
                self._delayed.append((now + self.config.latency_spike_ns, ev))
                self.injected_reorders += 1
                continue

            out.append(ev)
            if (
                isinstance(ev.payload, Fill)
                and (float(self._rng.uniform()) < self.config.duplicate_fill_prob)
                or (
                    ev.kind == EventKind.ORDER_ACK
                    and float(self._rng.uniform()) < self.config.duplicate_ack_prob
                )
            ):
                self.injected_duplicates += 1
                out.append(ev)

        if len(out) >= 2 and float(self._rng.uniform()) < self.config.out_of_order_prob:
            self.injected_reorders += 1
            out[0], out[-1] = out[-1], out[0]
        return out

    def query_open_orders(self) -> tuple[RestingOrder, ...]:
        if not self._inner.is_connected(None):
            return ()
        return self._inner.query_open_orders()
