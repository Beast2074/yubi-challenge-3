"""Exchange throughput measurement tests (Phase P1 acceptance benchmark)."""

from __future__ import annotations

import time

import numpy as np

from aegis.core.config import ScenarioConfig
from aegis.core.types import Order, OrderType, Side
from aegis.exchange.book import OrderBook
from aegis.exchange.engine import Arena


def measure_book_throughput(n_orders: int = 50_000) -> dict[str, float]:
    """Measure pure `OrderBook.submit` matching throughput on a realistic workload."""
    book = OrderBook(tick_size=0.01, lot_size=1)
    rng = np.random.default_rng(np.random.PCG64(np.random.SeedSequence(777)))
    sides = rng.integers(0, 2, size=n_orders)
    tick_offsets = rng.integers(-5, 6, size=n_orders)
    qtys = rng.integers(1, 6, size=n_orders)
    agents = ("mm", "noise", "taker")
    orders = [
        Order(
            client_order_id=f"bk-{i}",
            agent_id=agents[i % 3],
            side=Side.BUY if sides[i] == 0 else Side.SELL,
            price=round((10_000 + int(tick_offsets[i])) * 0.01, 2),
            qty=int(qtys[i]),
            order_type=OrderType.LIMIT,
            ts_sim_ns=i * 1_000,
        )
        for i in range(n_orders)
    ]
    fills = 0
    t0 = time.perf_counter()
    for order in orders:
        res = book.submit(order)
        fills += len(res.fills)
    elapsed = max(1e-9, time.perf_counter() - t0)
    return {
        "orders": float(n_orders),
        "fills": float(fills),
        "elapsed_s": elapsed,
        "orders_per_sec": n_orders / elapsed,
    }


def measure_arena_throughput(n_events: int = 50_000) -> dict[str, float]:
    """Run a deterministic `n_events` Arena workload (with journal + conservation)."""
    scenario = ScenarioConfig(
        name="throughput_p1",
        tick_size=0.01,
        lot_size=1,
        initial_price=100.0,
        episode_seconds=60,
        our_latency_us_median=300.0,
        our_latency_sigma=0.0,
        rival_latency_us_median_range=(200.0, 800.0),
        maker_rebate_per_share=0.001,
        taker_fee_per_share=0.002,
        starting_capital=100_000.0,
        base_volatility=0.015,
        jump_intensity=0.05,
        noise_arrival_rate=15.0,
        informed_share=0.05,
    )
    arena = Arena(scenario, master_seed=777, check_conservation=True)
    for agent_id in ("mm", "noise", "taker"):
        arena.register_agent(agent_id)

    rng = np.random.default_rng(np.random.PCG64(np.random.SeedSequence(777)))
    sides = rng.integers(0, 2, size=n_events)
    tick_offsets = rng.integers(-5, 6, size=n_events)
    qtys = rng.integers(1, 6, size=n_events)
    agents = ("mm", "noise", "taker")

    for i in range(n_events):
        price = round((10_000 + int(tick_offsets[i])) * 0.01, 2)
        arena.schedule_submit(
            Order(
                client_order_id=f"tp-{i}",
                agent_id=agents[i % 3],
                side=Side.BUY if sides[i] == 0 else Side.SELL,
                price=price,
                qty=int(qtys[i]),
                order_type=OrderType.LIMIT,
                ts_sim_ns=i * 1_000,
            ),
            apply_latency=False,
        )

    t0 = time.perf_counter()
    res = arena.run()
    elapsed = max(1e-9, time.perf_counter() - t0)
    return {
        "events": float(res.events_processed),
        "fills": float(res.total_fills),
        "elapsed_s": elapsed,
        "events_per_sec": res.events_processed / elapsed,
    }


def test_exchange_throughput_smoke() -> None:
    """Measure exchange book and arena throughput and verify positive rate."""
    book_stats = measure_book_throughput(n_orders=10_000)
    arena_stats = measure_arena_throughput(n_events=10_000)
    assert book_stats["orders_per_sec"] > 5_000.0
    assert arena_stats["events"] == 10_000.0
    assert arena_stats["events_per_sec"] > 1_000.0
