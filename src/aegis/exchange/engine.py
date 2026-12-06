"""Discrete-event exchange simulation loop (`Arena`).

Invariants:
    - Priority queue orders events strictly by `(arrival_time_ns, tie_break_seq)`.
    - Per-agent lognormal latencies derive solely from seeded `Generator(PCG64)` streams.
    - Exchange-side conservation (`INV-03`) is checked after every matching event.
    - Same seed + config + submitted schedule yields identical `journal_hash` and `state_hash`.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from aegis.core.clock import SimClock
from aegis.core.config import ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.core.types import EventKind, Fill, MarketEvent, Order, Side
from aegis.exchange.book import OrderBook
from aegis.exchange.journal import (
    EventJournal,
    ExchangeAccount,
    apply_fills_to_accounts,
    assert_conservation,
    compute_exchange_state_hash,
)
from aegis.exchange.models import reject_match, reject_replace


@dataclass(frozen=True, slots=True)
class LatencyModel:
    """Lognormal per-agent network latency sampler (returns integer nanoseconds)."""

    median_us: float
    sigma: float

    def sample_ns(self, rng: np.random.Generator) -> int:
        """Draw one non-negative integer nanosecond delay."""
        if self.sigma == 0.0:
            return round(self.median_us * 1_000.0)
        mu = math.log(self.median_us)
        delay_us = float(rng.lognormal(mean=mu, sigma=self.sigma))
        return max(1, round(delay_us * 1_000.0))


@dataclass(frozen=True, slots=True)
class SubmitCommand:
    """Command scheduled into the discrete-event priority queue."""

    order: Order


@dataclass(frozen=True, slots=True)
class CancelCommand:
    """Cancel command scheduled into the discrete-event priority queue."""

    agent_id: str
    order_id: str
    ts_sim_ns: int


@dataclass(frozen=True, slots=True)
class ReplaceCommand:
    """Cancel/replace command scheduled into the discrete-event priority queue."""

    old_order_id: str
    new_order: Order


@dataclass(frozen=True, slots=True)
class CallbackEvent:
    """Timed simulation callback (e.g. exogenous agent action or timer tick)."""

    callback: Callable[[Arena], None]


CommandPayload = SubmitCommand | CancelCommand | ReplaceCommand | CallbackEvent


@dataclass(order=True, slots=True)
class _QueuedEvent:
    ts_ns: int
    tie_seq: int
    payload: CommandPayload = field(compare=False)


@dataclass(frozen=True, slots=True)
class ArenaResult:
    """Summary returned at completion of a discrete-event simulation run."""

    events_processed: int
    total_fills: int
    journal_hash: str
    state_hash: str
    fees_collected: float
    accounts: dict[str, ExchangeAccount]


class Arena:
    """Discrete-event exchange matching simulator with deterministic tie-breaking."""

    def __init__(
        self,
        scenario: ScenarioConfig,
        *,
        master_seed: int,
        journal_path: Path | None = None,
        check_conservation: bool = True,
        default_max_position: int | None = None,
    ) -> None:
        self.scenario = scenario
        self.clock = SimClock(start_ns=0)
        self.rng_streams = RngStreams(master_seed)
        self.book = OrderBook(
            tick_size=scenario.tick_size,
            lot_size=scenario.lot_size,
            maker_rebate_per_share=scenario.maker_rebate_per_share,
            taker_fee_per_share=scenario.taker_fee_per_share,
        )
        self.journal = EventJournal(journal_path)
        self.accounts: dict[str, ExchangeAccount] = {}
        self.fees_collected: float = 0.0
        self.check_conservation = check_conservation
        self._default_max_position = default_max_position

        self._queue: list[_QueuedEvent] = []
        self._tie_seq: int = 0
        self._market_seq: int = 0
        self._events_processed: int = 0
        self._total_fills: int = 0
        self._agent_latencies: dict[str, LatencyModel] = {}
        self._agent_rngs: dict[str, np.random.Generator] = {}
        self._listeners: dict[str, Callable[[MarketEvent], None]] = {}
        self._max_positions: dict[str, int | None] = {}
        self._trade_listener: Callable[[Fill], None] | None = None

    def set_trade_listener(self, on_trade: Callable[[Fill], None] | None) -> None:
        """Register an observer callback notified once per match via the taker fill."""
        self._trade_listener = on_trade

    def register_agent(
        self,
        agent_id: str,
        *,
        latency: LatencyModel | None = None,
        on_event: Callable[[MarketEvent], None] | None = None,
        max_position: int | None = None,
    ) -> None:
        """Register an agent ledger, independent latency RNG stream, and optional callback."""
        if agent_id not in self.accounts:
            self.accounts[agent_id] = ExchangeAccount()
            self.journal.append(
                ts_sim_ns=self.clock.now_ns(),
                kind="REGISTER_AGENT",
                payload={"agent_id": agent_id},
            )
        if latency is not None:
            self._agent_latencies[agent_id] = latency
        if agent_id not in self._agent_rngs:
            self._agent_rngs[agent_id] = self.rng_streams.spawn(f"latency:{agent_id}")
        if on_event is not None:
            self._listeners[agent_id] = on_event
        if max_position is not None:
            self._max_positions[agent_id] = int(max_position)

    def _exceeds_position_limit(self, order: Order, *, exclude_qty: int = 0) -> bool:
        limit = self._max_positions.get(order.agent_id, self._default_max_position)
        if limit is None:
            return False
        inv = self.accounts.get(order.agent_id, ExchangeAccount()).inventory
        open_q = max(0, self.book.open_qty(order.agent_id, order.side) - exclude_qty)
        if order.side == Side.BUY:
            return inv + open_q + order.qty > limit
        return inv - open_q - order.qty < -limit

    def _latency_ns(self, agent_id: str) -> int:
        model = self._agent_latencies.get(agent_id)
        if model is None:
            return 0
        rng = self._agent_rngs[agent_id]
        return model.sample_ns(rng)

    def _push(self, ts_ns: int, payload: CommandPayload) -> None:
        if ts_ns < self.clock.now_ns():
            raise ValueError(f"Cannot schedule event in the past: {ts_ns} < {self.clock.now_ns()}")
        self._tie_seq += 1
        heapq.heappush(
            self._queue, _QueuedEvent(ts_ns=ts_ns, tie_seq=self._tie_seq, payload=payload)
        )

    def schedule_submit(self, order: Order, *, apply_latency: bool = True) -> int:
        """Schedule an order submission and return its deterministic arrival timestamp."""
        delay = self._latency_ns(order.agent_id) if apply_latency else 0
        arrival_ns = order.ts_sim_ns + delay
        self._push(arrival_ns, SubmitCommand(order=order))
        return arrival_ns

    def schedule_cancel(
        self, agent_id: str, order_id: str, ts_sim_ns: int, *, apply_latency: bool = True
    ) -> int:
        """Schedule a cancellation and return its deterministic arrival timestamp."""
        delay = self._latency_ns(agent_id) if apply_latency else 0
        arrival_ns = ts_sim_ns + delay
        self._push(
            arrival_ns, CancelCommand(agent_id=agent_id, order_id=order_id, ts_sim_ns=ts_sim_ns)
        )
        return arrival_ns

    def schedule_replace(
        self, old_order_id: str, new_order: Order, *, apply_latency: bool = True
    ) -> int:
        """Schedule a cancel/replace and return its deterministic arrival timestamp."""
        delay = self._latency_ns(new_order.agent_id) if apply_latency else 0
        arrival_ns = new_order.ts_sim_ns + delay
        self._push(arrival_ns, ReplaceCommand(old_order_id=old_order_id, new_order=new_order))
        return arrival_ns

    def schedule_callback(self, ts_ns: int, callback: Callable[[Arena], None]) -> None:
        """Schedule a deterministic simulation callback at `ts_ns`."""
        self._push(ts_ns, CallbackEvent(callback=callback))

    def _emit_fill(self, fill: Fill) -> None:
        if not fill.is_maker and self._trade_listener is not None:
            self._trade_listener(fill)
        listener = self._listeners.get(fill.agent_id)
        if listener is not None:
            self._market_seq += 1
            listener(
                MarketEvent(
                    kind=EventKind.FILL,
                    seq=self._market_seq,
                    ts_sim_ns=fill.ts_sim_ns,
                    payload=fill,
                )
            )

    def _serialize_order(self, order: Order, arrival_ns: int) -> dict[str, Any]:
        return {
            "client_order_id": order.client_order_id,
            "agent_id": order.agent_id,
            "side": order.side.value,
            "price": order.price,
            "qty": order.qty,
            "order_type": order.order_type.value,
            "ts_sim_ns": arrival_ns,
        }

    def _handle_submit(self, cmd: SubmitCommand, ts_ns: int) -> None:
        arrived_order = Order(
            client_order_id=cmd.order.client_order_id,
            agent_id=cmd.order.agent_id,
            side=cmd.order.side,
            price=cmd.order.price,
            qty=cmd.order.qty,
            order_type=cmd.order.order_type,
            ts_sim_ns=ts_ns,
        )
        res = (
            reject_match("position_limit_exceeded")
            if self._exceeds_position_limit(arrived_order)
            else self.book.submit(arrived_order)
        )
        self.fees_collected = apply_fills_to_accounts(res.fills, self.accounts, self.fees_collected)
        self._total_fills += len(res.fills)
        if self.check_conservation:
            assert_conservation(self.accounts, self.fees_collected)
        self.journal.append(
            ts_sim_ns=ts_ns,
            kind="SUBMIT",
            payload={
                "order": self._serialize_order(arrived_order, ts_ns),
                "accepted": res.accepted,
                "resting": res.resting,
                "fills": [
                    {"exec_id": f.exec_id, "qty": f.qty, "price": f.price} for f in res.fills
                ],
                "stp_cancelled": len(res.cancelled),
                "reject_reason": res.reject_reason,
            },
        )
        for fill in res.fills:
            self._emit_fill(fill)
        if not res.accepted:
            listener = self._listeners.get(arrived_order.agent_id)
            if listener is not None:
                self._market_seq += 1
                listener(
                    MarketEvent(
                        kind=EventKind.REJECT,
                        seq=self._market_seq,
                        ts_sim_ns=ts_ns,
                        payload=arrived_order,
                    )
                )

    def _handle_cancel(self, cmd: CancelCommand, ts_ns: int) -> None:
        res = self.book.cancel(cmd.order_id)
        if self.check_conservation:
            assert_conservation(self.accounts, self.fees_collected)
        self.journal.append(
            ts_sim_ns=ts_ns,
            kind="CANCEL",
            payload={
                "agent_id": cmd.agent_id,
                "order_id": cmd.order_id,
                "accepted": res.accepted,
                "reject_reason": res.reject_reason,
            },
        )

    def _handle_replace(self, cmd: ReplaceCommand, ts_ns: int) -> None:
        arrived_new = Order(
            client_order_id=cmd.new_order.client_order_id,
            agent_id=cmd.new_order.agent_id,
            side=cmd.new_order.side,
            price=cmd.new_order.price,
            qty=cmd.new_order.qty,
            order_type=cmd.new_order.order_type,
            ts_sim_ns=ts_ns,
        )
        old_resting = self.book._orders.get(cmd.old_order_id)
        excl = (
            old_resting.remaining_qty
            if (old_resting is not None and old_resting.side == arrived_new.side)
            else 0
        )
        rep = (
            reject_replace(cmd.old_order_id, arrived_new.client_order_id, "position_limit_exceeded")
            if self._exceeds_position_limit(arrived_new, exclude_qty=excl)
            else self.book.replace(cmd.old_order_id, arrived_new)
        )
        fills = rep.match_result.fills if rep.match_result is not None else ()
        self.fees_collected = apply_fills_to_accounts(fills, self.accounts, self.fees_collected)
        self._total_fills += len(fills)
        if self.check_conservation:
            assert_conservation(self.accounts, self.fees_collected)
        self.journal.append(
            ts_sim_ns=ts_ns,
            kind="REPLACE",
            payload={
                "old_order_id": cmd.old_order_id,
                "new_order": self._serialize_order(arrived_new, ts_ns),
                "accepted": rep.accepted,
                "preserved_priority": rep.preserved_priority,
                "fills": [{"exec_id": f.exec_id, "qty": f.qty, "price": f.price} for f in fills],
                "reject_reason": rep.reject_reason,
            },
        )
        for fill in fills:
            self._emit_fill(fill)

    def step(self) -> bool:
        """Process the next queued event; return False if queue is empty."""
        if not self._queue:
            return False
        ev = heapq.heappop(self._queue)
        self.clock.advance_to(ev.ts_ns)
        self._events_processed += 1

        if isinstance(ev.payload, SubmitCommand):
            self._handle_submit(ev.payload, ev.ts_ns)
        elif isinstance(ev.payload, CancelCommand):
            self._handle_cancel(ev.payload, ev.ts_ns)
        elif isinstance(ev.payload, ReplaceCommand):
            self._handle_replace(ev.payload, ev.ts_ns)
        else:
            ev.payload.callback(self)
        return True

    def run(self, until_ns: int | None = None) -> ArenaResult:
        """Drain queued events up to `until_ns` (or until empty if None)."""
        while self._queue:
            if until_ns is not None and self._queue[0].ts_ns > until_ns:
                break
            self.step()
        return ArenaResult(
            events_processed=self._events_processed,
            total_fills=self._total_fills,
            journal_hash=self.journal.journal_hash(),
            state_hash=compute_exchange_state_hash(
                self.book,
                self.accounts,
                self.fees_collected,
            ),
            fees_collected=self.fees_collected,
            accounts=dict(self.accounts),
        )
