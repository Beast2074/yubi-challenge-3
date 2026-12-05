"""Unit tests covering price-time priority, STP, IOC, POST_ONLY, replace, and journal."""

from __future__ import annotations

from pathlib import Path

import pytest

from aegis.core.config import load_config
from aegis.core.types import Order, OrderType, Side
from aegis.exchange.book import OrderBook
from aegis.exchange.engine import Arena, LatencyModel
from aegis.exchange.journal import replay_journal


def _ord(
    oid: str,
    agent: str,
    side: Side,
    price: float,
    qty: int,
    *,
    otype: OrderType = OrderType.LIMIT,
    ts_ns: int = 100,
) -> Order:
    return Order(
        client_order_id=oid,
        agent_id=agent,
        side=side,
        price=price,
        qty=qty,
        order_type=otype,
        ts_sim_ns=ts_ns,
    )


def test_price_time_priority_and_partial_fills() -> None:
    """Resting orders match best price first, then FIFO arrival sequence."""
    book = OrderBook(tick_size=0.01, lot_size=1)
    assert book.submit(_ord("a1", "m1", Side.SELL, 100.02, 4, ts_ns=1)).resting
    assert book.submit(_ord("a2", "m2", Side.SELL, 100.01, 3, ts_ns=2)).resting
    assert book.submit(_ord("a3", "m3", Side.SELL, 100.01, 5, ts_ns=3)).resting

    res = book.submit(_ord("b1", "taker", Side.BUY, 100.02, 10, ts_ns=4))
    assert res.accepted
    assert not res.resting
    maker_fills = [f for f in res.fills if f.is_maker]
    assert [(f.client_order_id, f.price, f.qty) for f in maker_fills] == [
        ("a2", 100.01, 3),
        ("a3", 100.01, 5),
        ("a1", 100.02, 2),
    ]
    assert [(o.order_id, o.remaining_qty) for o in book.resting_orders()] == [("a1", 2)]


def test_post_only_and_ioc_and_cancel_closed() -> None:
    """POST_ONLY rejects crosses; IOC expires unfilled remainder; cancel on filled returns False."""
    book = OrderBook(tick_size=0.01, lot_size=1)
    book.submit(_ord("s1", "maker", Side.SELL, 100.05, 5))

    po_bad = book.submit(_ord("po1", "taker", Side.BUY, 100.05, 2, otype=OrderType.POST_ONLY))
    assert not po_bad.accepted
    assert po_bad.reject_reason == "post_only_would_cross"

    ioc_res = book.submit(_ord("ioc1", "taker", Side.BUY, 100.05, 8, otype=OrderType.IOC))
    assert ioc_res.accepted
    assert not ioc_res.resting
    assert ioc_res.expired_qty == 3
    assert book.best_ask() is None

    # Cancelling an already-filled order returns accepted=False cleanly
    assert not book.cancel("s1").accepted


def test_self_trade_prevention_expires_maker() -> None:
    """STP removes resting self-orders and matches third-party liquidity behind them."""
    book = OrderBook(tick_size=0.01, lot_size=1)
    book.submit(_ord("own_ask", "mm", Side.SELL, 100.01, 5, ts_ns=1))
    book.submit(_ord("rival_ask", "rival", Side.SELL, 100.01, 4, ts_ns=2))

    res = book.submit(_ord("mm_buy", "mm", Side.BUY, 100.01, 4, ts_ns=3))
    assert res.accepted
    assert len(res.cancelled) == 1
    assert res.cancelled[0].order_id == "own_ask"
    assert res.cancelled[0].reason == "self_trade_prevention"
    assert all(f.agent_id != "mm" or not f.is_maker for f in res.fills)
    assert [f.agent_id for f in res.fills if f.is_maker] == ["rival"]


def test_replace_priority_and_corrupted_journal_detection(tmp_path: Path) -> None:
    """Shrink replace keeps FIFO priority; tampered journal hash raises ValueError."""
    book = OrderBook(tick_size=0.01, lot_size=1)
    book.submit(_ord("b1", "m1", Side.BUY, 100.00, 10, ts_ns=1))
    book.submit(_ord("b2", "m2", Side.BUY, 100.00, 5, ts_ns=2))

    rep = book.replace("b1", _ord("b1_r", "m1", Side.BUY, 100.00, 6, ts_ns=3))
    assert rep.accepted and rep.preserved_priority
    assert [o.order_id for o in book.resting_orders()] == ["b1_r", "b2"]

    cfg, _ = load_config(Path("configs/quick.yaml"))
    arena = Arena(cfg.scenario, master_seed=42, journal_path=tmp_path / "j.ndjson")
    arena.register_agent("m1", latency=LatencyModel(100.0, 0.0))
    arena.register_agent("m2", latency=LatencyModel(100.0, 0.0))
    arena.schedule_submit(_ord("x1", "m1", Side.BUY, 100.00, 3, ts_ns=0))
    arena.schedule_submit(_ord("x2", "m2", Side.SELL, 100.00, 3, ts_ns=0))
    arena.run()

    raw = (tmp_path / "j.ndjson").read_bytes()
    tampered = raw.replace(b'"qty":3', b'"qty":4', 1)
    with pytest.raises(ValueError, match="Corrupted journal"):
        replay_journal(
            tampered,
            tick_size=cfg.scenario.tick_size,
            lot_size=cfg.scenario.lot_size,
            maker_rebate_per_share=cfg.scenario.maker_rebate_per_share,
            taker_fee_per_share=cfg.scenario.taker_fee_per_share,
        )


def test_zero_fill_registered_agents_replay_state_hash() -> None:
    """Replay must preserve zero-fill registered agents in state_hash (INV-04 regression)."""
    cfg, _ = load_config(Path("configs/quick.yaml"))
    arena = Arena(cfg.scenario, master_seed=7)
    arena.register_agent("mm")
    arena.register_agent("idle_rival")
    arena.schedule_submit(_ord("only_mm", "mm", Side.BUY, 100.00, 1, ts_ns=1), apply_latency=False)
    res = arena.run()

    replay = replay_journal(
        arena.journal.journal_bytes(),
        tick_size=cfg.scenario.tick_size,
        lot_size=cfg.scenario.lot_size,
        maker_rebate_per_share=cfg.scenario.maker_rebate_per_share,
        taker_fee_per_share=cfg.scenario.taker_fee_per_share,
    )
    assert replay.state_hash == res.state_hash
