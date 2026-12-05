"""Differential tests proving OrderBook matches ReferenceBook (INV-11)."""

from __future__ import annotations

from collections import Counter

import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st
from tests.differential.reference_book import ReferenceBook

from aegis.core.types import Order, OrderType, Side
from aegis.exchange.book import OrderBook

AGENTS = ("mm", "noise_1", "noise_2", "informed")
ORDER_TYPES = (OrderType.LIMIT, OrderType.IOC, OrderType.POST_ONLY)

CASE_CLASSES: tuple[str, ...] = (
    "partial_fill",
    "multi_level_sweep",
    "ioc",
    "post_only_reject",
    "self_trade_prevention",
    "cancel_already_filled",
    "cancel_replace",
    "equal_timestamp_tie",
)
_DIFFERENTIAL_COUNTS: Counter[str] = Counter()


@st.composite
def order_stream_ops(draw: st.DrawFn) -> list[tuple[str, dict[str, object]]]:
    """Generate random submit/cancel/replace sequences covering all matching edges."""
    n_ops = draw(st.integers(min_value=25, max_value=85))
    ops: list[tuple[str, dict[str, object]]] = []
    known_ids: list[str] = []
    ts_ns = 1_000
    next_id = 1

    for _ in range(n_ops):
        op_kind = draw(
            st.sampled_from(["SUBMIT", "SUBMIT", "SUBMIT", "CANCEL", "REPLACE", "DUP_SUBMIT"])
        )
        if draw(st.booleans()):
            ts_ns += draw(st.integers(min_value=0, max_value=500))

        if op_kind == "CANCEL" and known_ids:
            target = draw(st.sampled_from([*known_ids, "missing-oid"]))
            ops.append(("CANCEL", {"order_id": target, "ts_ns": ts_ns}))
            continue

        if op_kind == "REPLACE" and known_ids:
            old_id = draw(st.sampled_from([*known_ids, "missing-oid"]))
            new_id = f"ord-{next_id}"
            next_id += 1
            known_ids.append(new_id)
            ops.append(
                (
                    "REPLACE",
                    {
                        "old_id": old_id,
                        "new_id": new_id,
                        "agent_id": draw(st.sampled_from(AGENTS)),
                        "side": draw(st.sampled_from([Side.BUY, Side.SELL])),
                        "ticks": draw(st.integers(min_value=9995, max_value=10005)),
                        "qty": draw(st.integers(min_value=1, max_value=10)),
                        "order_type": draw(st.sampled_from(ORDER_TYPES)),
                        "ts_ns": ts_ns,
                    },
                )
            )
            continue

        if op_kind == "DUP_SUBMIT" and known_ids:
            cid = draw(st.sampled_from(known_ids))
        else:
            cid = f"ord-{next_id}"
            next_id += 1
            known_ids.append(cid)

        ops.append(
            (
                "SUBMIT",
                {
                    "order_id": cid,
                    "agent_id": draw(st.sampled_from(AGENTS)),
                    "side": draw(st.sampled_from([Side.BUY, Side.SELL])),
                    "ticks": draw(st.integers(min_value=9995, max_value=10005)),
                    "qty": draw(st.integers(min_value=1, max_value=12)),
                    "order_type": draw(st.sampled_from(ORDER_TYPES)),
                    "ts_ns": ts_ns,
                },
            )
        )
    return ops


def run_differential_ops(
    ops: list[tuple[str, dict[str, object]]],
    fast: OrderBook,
    ref: ReferenceBook,
    *,
    counts: Counter[str] | None = None,
    emit_hypothesis_events: bool = False,
) -> None:
    """Execute `ops` against `fast` and `ref`, asserting exact parity at every step."""
    seen_events: set[str] = set()
    accepted_qty: dict[str, int] = {}
    filled_qty: Counter[str] = Counter()
    cancelled_ids: set[str] = set()
    prev_ts: int | None = None

    def _mark(label: str) -> None:
        seen_events.add(label)
        if counts is not None:
            counts[label] += 1

    for op_kind, data in ops:
        cur_ts = int(data["ts_ns"])  # type: ignore[call-overload]
        if prev_ts is not None and cur_ts == prev_ts:
            _mark("equal_timestamp_tie")
        prev_ts = cur_ts

        if op_kind == "SUBMIT":
            order = Order(
                client_order_id=str(data["order_id"]),
                agent_id=str(data["agent_id"]),
                side=data["side"],  # type: ignore[arg-type]
                price=round(int(data["ticks"]) * 0.01, 2),  # type: ignore[call-overload]
                qty=int(data["qty"]),  # type: ignore[call-overload]
                order_type=data["order_type"],  # type: ignore[arg-type]
                ts_sim_ns=cur_ts,
            )
            fast_res = fast.submit(order)
            ref_res = ref.submit(order)
            assert fast_res.accepted == ref_res["accepted"]
            assert fast_res.resting == ref_res["resting"]
            assert fast_res.reject_reason == ref_res["reason"]
            assert fast_res.fills == ref_res["fills"]

            if order.order_type == OrderType.IOC:
                _mark("ioc")
            if not fast_res.accepted and fast_res.reject_reason == "post_only_would_cross":
                _mark("post_only_reject")
            if fast_res.accepted:
                accepted_qty[order.client_order_id] = order.qty
            if any(c.reason == "self_trade_prevention" for c in fast_res.cancelled):
                _mark("self_trade_prevention")
                for c in fast_res.cancelled:
                    cancelled_ids.add(c.order_id)
            if fast_res.fills:
                taker_fills = [f for f in fast_res.fills if not f.is_maker]
                taker_traded = sum(f.qty for f in taker_fills)
                if taker_traded < order.qty:
                    _mark("partial_fill")
                if len({f.price for f in taker_fills}) >= 2:
                    _mark("multi_level_sweep")
                for f in fast_res.fills:
                    filled_qty[f.client_order_id] += f.qty
                    if f.is_maker and filled_qty[f.client_order_id] < accepted_qty.get(
                        f.client_order_id, 0
                    ):
                        _mark("partial_fill")

        elif op_kind == "CANCEL":
            oid = str(data["order_id"])
            fast_c = fast.cancel(oid)
            ref_c = ref.cancel(oid)
            assert fast_c.accepted == ref_c
            if (
                not fast_c.accepted
                and oid in accepted_qty
                and oid not in cancelled_ids
                and filled_qty[oid] >= accepted_qty[oid]
            ):
                _mark("cancel_already_filled")
            if fast_c.accepted:
                cancelled_ids.add(oid)

        elif op_kind == "REPLACE":
            old_id = str(data["old_id"])
            new_order = Order(
                client_order_id=str(data["new_id"]),
                agent_id=str(data["agent_id"]),
                side=data["side"],  # type: ignore[arg-type]
                price=round(int(data["ticks"]) * 0.01, 2),  # type: ignore[call-overload]
                qty=int(data["qty"]),  # type: ignore[call-overload]
                order_type=data["order_type"],  # type: ignore[arg-type]
                ts_sim_ns=cur_ts,
            )
            fast_rep = fast.replace(old_id, new_order)
            ref_rep = ref.replace(old_id, new_order)
            assert fast_rep.accepted == ref_rep["accepted"]
            assert fast_rep.reject_reason == ref_rep["reason"]
            fast_fills = fast_rep.match_result.fills if fast_rep.match_result else ()
            assert fast_fills == ref_rep["fills"]
            if fast_rep.accepted:
                _mark("cancel_replace")
                cancelled_ids.add(old_id)
                accepted_qty[new_order.client_order_id] = new_order.qty
                for f in fast_fills:
                    filled_qty[f.client_order_id] += f.qty

        fast_bid = fast.best_bid()
        fast_ask = fast.best_ask()
        assert (fast_bid.price if fast_bid else None) == ref.best_bid_price()
        assert (fast_ask.price if fast_ask else None) == ref.best_ask_price()
        if fast_bid is not None and fast_ask is not None:
            assert fast_bid.price < fast_ask.price

        fast_resting = [
            (o.order_id, o.agent_id, o.side, o.price, o.remaining_qty)
            for o in fast.resting_orders()
        ]
        assert fast_resting == ref.resting_snapshot()

    if emit_hypothesis_events:
        for label in sorted(seen_events):
            event(label)


@pytest.mark.invariant("INV-11")
@settings(max_examples=500, deadline=None)
@given(ops=order_stream_ops())
def test_order_book_matches_reference_engine(ops: list[tuple[str, dict[str, object]]]) -> None:
    """INV-11: Fast OrderBook produces identical state and fills to ReferenceBook."""
    run_differential_ops(
        ops,
        OrderBook(tick_size=0.01, lot_size=1),
        ReferenceBook(tick_size=0.01, lot_size=1),
        counts=_DIFFERENTIAL_COUNTS,
        emit_hypothesis_events=True,
    )


def test_differential_stream_covers_all_case_classes() -> None:
    """Prove Hypothesis INV-11 stream is non-vacuous across all required edge classes."""
    if sum(_DIFFERENTIAL_COUNTS.values()) == 0:
        test_order_book_matches_reference_engine()
    for label in CASE_CLASSES:
        assert _DIFFERENTIAL_COUNTS[label] >= 25, (
            f"Expected >=25 occurrences of {label!r}, got {_DIFFERENTIAL_COUNTS[label]}"
        )
