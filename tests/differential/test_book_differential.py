"""Differential tests proving OrderBook matches ReferenceBook (INV-11)."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.differential.reference_book import ReferenceBook

from aegis.core.types import Order, OrderType, Side
from aegis.exchange.book import OrderBook

AGENTS = ("mm", "noise_1", "noise_2", "informed")
ORDER_TYPES = (OrderType.LIMIT, OrderType.IOC, OrderType.POST_ONLY)


@st.composite
def order_stream_ops(draw: st.DrawFn) -> list[tuple[str, dict[str, object]]]:
    """Generate random submit/cancel/replace sequences covering all matching edges."""
    n_ops = draw(st.integers(min_value=15, max_value=80))
    ops: list[tuple[str, dict[str, object]]] = []
    known_ids: list[str] = []
    ts_ns = 1_000
    next_id = 1

    for _ in range(n_ops):
        op_kind = draw(
            st.sampled_from(["SUBMIT", "SUBMIT", "SUBMIT", "CANCEL", "REPLACE", "DUP_SUBMIT"])
        )
        if draw(st.booleans()):
            ts_ns += draw(st.integers(min_value=0, max_value=500))  # allows equal-timestamp ties

        if op_kind == "CANCEL" and known_ids:
            target = draw(st.sampled_from([*known_ids, "missing-oid"]))
            ops.append(("CANCEL", {"order_id": target}))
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
                        "qty": draw(st.integers(min_value=1, max_value=8)),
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
                    "qty": draw(st.integers(min_value=1, max_value=10)),
                    "order_type": draw(st.sampled_from(ORDER_TYPES)),
                    "ts_ns": ts_ns,
                },
            )
        )
    return ops


@pytest.mark.invariant("INV-11")
@settings(max_examples=500, deadline=None)
@given(ops=order_stream_ops())
def test_order_book_matches_reference_engine(ops: list[tuple[str, dict[str, object]]]) -> None:
    """INV-11: Fast OrderBook produces identical state and fills to ReferenceBook."""
    fast = OrderBook(tick_size=0.01, lot_size=1)
    ref = ReferenceBook(tick_size=0.01, lot_size=1)

    for op_kind, data in ops:
        if op_kind == "SUBMIT":
            order = Order(
                client_order_id=str(data["order_id"]),
                agent_id=str(data["agent_id"]),
                side=data["side"],  # type: ignore[arg-type]
                price=round(int(data["ticks"]) * 0.01, 2),  # type: ignore[call-overload]
                qty=int(data["qty"]),  # type: ignore[call-overload]
                order_type=data["order_type"],  # type: ignore[arg-type]
                ts_sim_ns=int(data["ts_ns"]),  # type: ignore[call-overload]
            )
            fast_res = fast.submit(order)
            ref_res = ref.submit(order)
            assert fast_res.accepted == ref_res["accepted"]
            assert fast_res.resting == ref_res["resting"]
            assert fast_res.reject_reason == ref_res["reason"]
            assert fast_res.fills == ref_res["fills"]

        elif op_kind == "CANCEL":
            oid = str(data["order_id"])
            assert fast.cancel(oid).accepted == ref.cancel(oid)

        elif op_kind == "REPLACE":
            new_order = Order(
                client_order_id=str(data["new_id"]),
                agent_id=str(data["agent_id"]),
                side=data["side"],  # type: ignore[arg-type]
                price=round(int(data["ticks"]) * 0.01, 2),  # type: ignore[call-overload]
                qty=int(data["qty"]),  # type: ignore[call-overload]
                order_type=data["order_type"],  # type: ignore[arg-type]
                ts_sim_ns=int(data["ts_ns"]),  # type: ignore[call-overload]
            )
            fast_rep = fast.replace(str(data["old_id"]), new_order)
            ref_rep = ref.replace(str(data["old_id"]), new_order)
            assert fast_rep.accepted == ref_rep["accepted"]
            assert fast_rep.reject_reason == ref_rep["reason"]
            fast_fills = fast_rep.match_result.fills if fast_rep.match_result else ()
            assert fast_fills == ref_rep["fills"]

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
