"""Deterministic event-replay ExchangeGateway with EXACT and CONSERVATIVE fill models.

Invariants (`INV-04`):
    - Same recorded tape/journal + same policy produces bit-identical fill stream & final state.
    - Conservative fill model strictly enforces ahead-of-queue volume depletion before filling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum

import orjson

from aegis.core.types import (
    BookLevel,
    BookSnapshot,
    EventKind,
    Fill,
    MarketEvent,
    Order,
    OrderType,
    Side,
)
from aegis.exchange.models import RestingOrder


class ReplayFillModel(StrEnum):
    """Counterfactual fill model used while replaying recorded market feeds."""

    EXACT = "EXACT"
    CONSERVATIVE = "CONSERVATIVE"


@dataclass(frozen=True, slots=True)
class ReplayFrame:
    """Single historical snapshot + trade tape slice delivered at `ts_sim_ns`."""

    ts_sim_ns: int
    snapshot: BookSnapshot
    trades: tuple[tuple[Side, float, int], ...] = ()  # (aggressor_side, price, qty)


def frames_from_journal_bytes(raw: bytes, *, tick_size: float = 0.01) -> tuple[ReplayFrame, ...]:
    """Extract chronological `ReplayFrame` events from recorded Arena NDJSON journal."""
    frames: list[ReplayFrame] = []
    seq = 0
    for line in raw.splitlines():
        if not line.strip():
            continue
        rec = orjson.loads(line)
        if rec.get("kind") != "SUBMIT":
            continue
        payload = rec["payload"]
        order_d = payload["order"]
        fills = payload.get("fills", [])
        px = float(order_d["price"])
        ts = int(rec["ts_sim_ns"])
        side = Side(order_d["side"])
        trades: list[tuple[Side, float, int]] = []
        last_px = px
        for f in fills:
            f_px = float(f["price"])
            f_qty = int(f["qty"])
            trades.append((side, f_px, f_qty))
            last_px = f_px
        seq += 1
        snap = BookSnapshot(
            ts_sim_ns=ts,
            seq=seq,
            bids=(BookLevel(price=round(max(tick_size, last_px - tick_size), 10), qty=10),),
            asks=(BookLevel(price=round(last_px + tick_size, 10), qty=10),),
        )
        frames.append(ReplayFrame(ts_sim_ns=ts, snapshot=snap, trades=tuple(trades)))
    return tuple(frames)


class ReplayGateway:
    """Causal recorded-tape `ExchangeGateway` supporting `EXACT` and `CONSERVATIVE` fills."""

    def __init__(
        self,
        *,
        agent_id: str,
        frames: Sequence[ReplayFrame],
        fill_model: ReplayFillModel = ReplayFillModel.CONSERVATIVE,
        maker_rebate_per_share: float = 0.001,
        taker_fee_per_share: float = 0.002,
    ) -> None:
        self._agent_id = agent_id
        self._frames = tuple(frames)
        self._cursor: int = 0
        self.fill_model = fill_model
        self.maker_rebate = float(maker_rebate_per_share)
        self.taker_fee = float(taker_fee_per_share)

        self._resting: dict[str, tuple[RestingOrder, int]] = {}  # order_id -> (order, queue_ahead)
        self._inbox: list[MarketEvent] = []
        self._seq: int = 0
        self._exec_seq: int = 0
        self._last_md_ns: int = 0
        self._last_snap: BookSnapshot | None = None

    @property
    def agent_id(self) -> str:
        """Participant ID bound to this replay session."""
        return self._agent_id

    def is_connected(self, ts_sim_ns: int | None = None) -> bool:
        del ts_sim_ns
        return True

    def last_market_data_ns(self) -> int:
        return self._last_md_ns

    def _queue_ahead_for(self, side: Side, price: float) -> int:
        if self._last_snap is None:
            return 0
        levels = self._last_snap.bids if side == Side.BUY else self._last_snap.asks
        for lvl in levels:
            if abs(lvl.price - price) <= 1e-9:
                return lvl.qty
        return 0

    def _emit(
        self, kind: EventKind, ts_sim_ns: int, payload: BookSnapshot | Fill | Order | None
    ) -> None:
        self._seq += 1
        self._inbox.append(
            MarketEvent(kind=kind, seq=self._seq, ts_sim_ns=ts_sim_ns, payload=payload)
        )

    def _next_exec_id(self) -> str:
        self._exec_seq += 1
        return f"rep-exec-{self._exec_seq}"

    def submit(self, order: Order) -> bool:
        """Accept causal order submission against current replay snapshot."""
        snap = self._last_snap
        best_b = snap.bids[0].price if snap and snap.bids else None
        best_a = snap.asks[0].price if snap and snap.asks else None
        crosses = (
            order.side == Side.BUY and best_a is not None and order.price >= best_a - 1e-9
        ) or (order.side == Side.SELL and best_b is not None and order.price <= best_b + 1e-9)
        if order.order_type == OrderType.POST_ONLY and crosses:
            self._emit(EventKind.REJECT, order.ts_sim_ns, order)
            return True

        self._emit(EventKind.ORDER_ACK, order.ts_sim_ns, order)
        if crosses:
            exec_px = (
                best_a
                if (order.side == Side.BUY and best_a is not None)
                else (best_b if (order.side == Side.SELL and best_b is not None) else order.price)
            )
            fill = Fill(
                exec_id=self._next_exec_id(),
                client_order_id=order.client_order_id,
                agent_id=order.agent_id,
                side=order.side,
                price=exec_px,
                qty=order.qty,
                fee=order.qty * self.taker_fee,
                ts_sim_ns=order.ts_sim_ns,
                is_maker=False,
            )
            self._emit(EventKind.FILL, order.ts_sim_ns, fill)
            return True

        if order.order_type == OrderType.IOC:
            return True

        q_ahead = (
            self._queue_ahead_for(order.side, order.price)
            if self.fill_model == ReplayFillModel.CONSERVATIVE
            else 0
        )
        rest = RestingOrder(
            order_id=order.client_order_id,
            agent_id=order.agent_id,
            side=order.side,
            price_ticks=round(order.price * 100),
            price=order.price,
            remaining_qty=order.qty,
            seq=self._seq,
            ts_sim_ns=order.ts_sim_ns,
        )
        self._resting[order.client_order_id] = (rest, q_ahead)
        return True

    def cancel(self, order_id: str, ts_sim_ns: int) -> bool:
        if order_id in self._resting:
            rest, _ = self._resting.pop(order_id)
            dummy = Order(
                client_order_id=rest.order_id,
                agent_id=rest.agent_id,
                side=rest.side,
                price=rest.price,
                qty=rest.remaining_qty,
                order_type=OrderType.LIMIT,
                ts_sim_ns=ts_sim_ns,
            )
            self._emit(EventKind.CANCEL_ACK, ts_sim_ns, dummy)
            return True
        return False

    def replace(self, old_order_id: str, new_order: Order) -> bool:
        self.cancel(old_order_id, new_order.ts_sim_ns)
        return self.submit(new_order)

    def cancel_all(self, ts_sim_ns: int) -> int:
        ids = list(self._resting.keys())
        for oid in ids:
            self.cancel(oid, ts_sim_ns)
        return len(ids)

    def step_to(self, ts_sim_ns: int) -> None:
        """Advance replay tape strictly up to `ts_sim_ns` and match passive quotes."""
        while (
            self._cursor < len(self._frames) and self._frames[self._cursor].ts_sim_ns <= ts_sim_ns
        ):
            frame = self._frames[self._cursor]
            self._cursor += 1
            self._last_snap = frame.snapshot
            self._last_md_ns = max(self._last_md_ns, frame.ts_sim_ns)
            self._emit(EventKind.BOOK_SNAPSHOT, frame.ts_sim_ns, frame.snapshot)

            for agg_side, tr_px, tr_qty in frame.trades:
                self._match_passive_against_trade(
                    agg_side=agg_side, tr_px=tr_px, tr_qty=tr_qty, ts_ns=frame.ts_sim_ns
                )

    def _match_passive_against_trade(
        self, *, agg_side: Side, tr_px: float, tr_qty: int, ts_ns: int
    ) -> None:
        rem_trade = tr_qty
        # A seller aggressor hits our resting BUY orders; buyer aggressor lifts our SELL orders
        target_side = Side.BUY if agg_side == Side.SELL else Side.SELL
        for oid in list(self._resting.keys()):
            if rem_trade <= 0:
                break
            rest, q_ahead = self._resting[oid]
            if rest.side != target_side:
                continue
            price_touches = (
                (tr_px <= rest.price + 1e-9)
                if rest.side == Side.BUY
                else (tr_px >= rest.price - 1e-9)
            )
            if not price_touches:
                continue
            # Strictly better trade-through bypasses top queue; touch consumes ahead queue first
            strictly_through = (
                (tr_px < rest.price - 1e-9)
                if rest.side == Side.BUY
                else (tr_px > rest.price + 1e-9)
            )
            avail = rem_trade
            if (
                self.fill_model == ReplayFillModel.CONSERVATIVE
                and not strictly_through
                and q_ahead > 0
            ):
                consumed = min(q_ahead, avail)
                q_ahead -= consumed
                avail -= consumed
                self._resting[oid] = (rest, q_ahead)
                if avail <= 0:
                    rem_trade = 0
                    continue
            fill_qty = min(rest.remaining_qty, avail)
            if fill_qty <= 0:
                continue
            rem_trade -= fill_qty
            new_rem = rest.remaining_qty - fill_qty
            fill = Fill(
                exec_id=self._next_exec_id(),
                client_order_id=rest.order_id,
                agent_id=rest.agent_id,
                side=rest.side,
                price=rest.price,
                qty=fill_qty,
                fee=-fill_qty * self.maker_rebate,
                ts_sim_ns=ts_ns,
                is_maker=True,
            )
            self._emit(EventKind.FILL, ts_ns, fill)
            if new_rem == 0:
                self._resting.pop(oid, None)
            else:
                self._resting[oid] = (replace(rest, remaining_qty=new_rem), q_ahead)

    def poll_events(self, ts_sim_ns: int | None = None) -> list[MarketEvent]:
        if ts_sim_ns is not None:
            self.step_to(ts_sim_ns)
        out = self._inbox
        self._inbox = []
        return out

    def query_open_orders(self) -> tuple[RestingOrder, ...]:
        return tuple(pair[0] for pair in self._resting.values())
