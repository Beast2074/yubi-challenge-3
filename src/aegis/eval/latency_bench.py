"""Microsecond latency & throughput benchmarks verifying INV-14 cleanly (GC disabled)."""

from __future__ import annotations

import gc
import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from aegis.agents.aegis_agent import AegisAgent
from aegis.agents.base import PublicMarketView
from aegis.core.config import AegisConfig, RiskConfig, ScenarioConfig
from aegis.core.types import BookLevel, BookSnapshot, Order, OrderType, Side
from aegis.exchange.book import OrderBook
from aegis.exchange.engine import Arena


@dataclass(frozen=True, slots=True)
class LatencyBenchResult:
    """Structured INV-14 timing & throughput summary."""

    book_only_orders_per_s: float
    arena_full_events_per_s: float
    policy_step_p50_us: float
    policy_step_p95_us: float
    policy_step_p99_us: float
    policy_step_max_us: float
    n_iterations: int

    def to_dict(self) -> dict[str, object]:
        """Serialize to JSON-ready plain dictionary."""
        return asdict(self)


def _dummy_scenario() -> ScenarioConfig:
    return ScenarioConfig(
        name="bench",
        tick_size=0.01,
        lot_size=1,
        initial_price=100.0,
        episode_seconds=60,
        our_latency_us_median=300.0,
        our_latency_sigma=0.25,
        rival_latency_us_median_range=(200.0, 500.0),
        maker_rebate_per_share=0.001,
        taker_fee_per_share=0.002,
        starting_capital=100_000.0,
        base_volatility=0.015,
        jump_intensity=0.05,
        noise_arrival_rate=15.0,
        informed_share=0.05,
    )


def run_latency_benchmark(
    cfg: AegisConfig,
    *,
    book_orders: int = 20_000,
    arena_events: int = 20_000,
    policy_iters: int = 2_000,
    warmup_iters: int = 200,
) -> LatencyBenchResult:
    """Measure pure OrderBook, full Arena (journal+conservation), and AegisAgent hot-path p99."""
    # 1. Pure OrderBook throughput (GC disabled cleanly)
    book = OrderBook(tick_size=0.01, lot_size=1)
    orders = [
        Order(
            client_order_id=f"b-{i}",
            agent_id="mm" if i % 2 == 0 else "tk",
            side=Side.BUY if i % 2 == 0 else Side.SELL,
            price=round(100.00 + ((i % 5) - 2) * 0.01, 2),
            qty=1 + (i % 3),
            order_type=OrderType.LIMIT,
            ts_sim_ns=i * 10_000,
        )
        for i in range(book_orders)
    ]
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        t0 = time.perf_counter()
        for o in orders:
            book.submit(o)
        book_dt = max(1e-9, time.perf_counter() - t0)
        book_eps = book_orders / book_dt
    finally:
        if was_enabled:
            gc.enable()

    # 2. Full-fidelity Arena throughput (Journal SHA-256 chain + assert_conservation)
    arena = Arena(_dummy_scenario(), master_seed=777, check_conservation=True)
    arena.register_agent("mm")
    arena.register_agent("tk")
    for i in range(arena_events):
        arena.schedule_submit(
            Order(
                client_order_id=f"a-{i}",
                agent_id="mm" if i % 2 == 0 else "tk",
                side=Side.BUY if i % 2 == 0 else Side.SELL,
                price=round(100.00 + ((i % 5) - 2) * 0.01, 2),
                qty=1 + (i % 3),
                order_type=OrderType.LIMIT,
                ts_sim_ns=(i + 1) * 10_000,
            ),
            apply_latency=False,
        )
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        t1 = time.perf_counter()
        arena.run()
        arena_dt = max(1e-9, time.perf_counter() - t1)
        arena_eps = arena_events / arena_dt
    finally:
        if was_enabled:
            gc.enable()

    # 3. Hot-path AegisAgent decision latency (Numba pre-warmed, warmup discarded, GC disabled)
    agent = AegisAgent("subject", np.random.default_rng(42), config=cfg)
    snap_base = BookSnapshot(
        ts_sim_ns=0,
        seq=0,
        bids=(BookLevel(99.99, 5), BookLevel(99.98, 10)),
        asks=(BookLevel(100.01, 5), BookLevel(100.02, 10)),
    )
    lat_us = np.empty(policy_iters, dtype=np.float64)
    total_steps = warmup_iters + policy_iters

    # Pre-build snapshots outside timing loop so we time strategy+risk+OMS only
    views: list[tuple[int, PublicMarketView]] = []
    for k in range(total_steps):
        ts = (k + 1) * 10_000_000
        mid_shift = 0.01 * math.sin(k * 0.1)
        b1 = round(99.99 + mid_shift, 2)
        a1 = round(b1 + 0.02, 2)
        snap = BookSnapshot(
            ts_sim_ns=ts,
            seq=k + 1,
            bids=(BookLevel(b1, 5), BookLevel(round(b1 - 0.01, 2), 10)),
            asks=(BookLevel(a1, 5), BookLevel(round(a1 + 0.01, 2), 10)),
        )
        views.append(
            (
                ts,
                PublicMarketView(
                    ts_sim_ns=ts,
                    tick_size=0.01,
                    lot_size=1,
                    best_bid=b1,
                    best_ask=a1,
                    mid_price=0.5 * (b1 + a1),
                    last_mid_price=0.5 * (b1 + a1),
                    snapshot=snap,
                    inventory=(k % 7) - 3,
                    cash=0.0,
                    resting_orders=(),
                ),
            )
        )
    del snap_base

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for k, (ts, view) in enumerate(views):
            t_start = time.perf_counter_ns()
            agent.on_step(ts, view)
            dt_ns = time.perf_counter_ns() - t_start
            if k >= warmup_iters:
                lat_us[k - warmup_iters] = dt_ns / 1_000.0
    finally:
        if was_enabled:
            gc.enable()

    p50, p95, p99 = np.percentile(lat_us, [50.0, 95.0, 99.0])
    return LatencyBenchResult(
        book_only_orders_per_s=round(book_eps, 1),
        arena_full_events_per_s=round(arena_eps, 1),
        policy_step_p50_us=round(float(p50), 2),
        policy_step_p95_us=round(float(p95), 2),
        policy_step_p99_us=round(float(p99), 2),
        policy_step_max_us=round(float(np.max(lat_us)), 2),
        n_iterations=policy_iters,
    )


def default_bench_config() -> AegisConfig:
    """Return compact valid `AegisConfig` for standalone latency benchmarking."""
    from pathlib import Path

    import yaml

    quick = Path(__file__).resolve().parents[3] / "configs" / "quick.yaml"
    if quick.is_file():
        return AegisConfig.model_validate(yaml.safe_load(quick.read_text(encoding="utf-8")))
    from aegis.core.config import AgentConfig, EvalConfig, SeedRange

    return AegisConfig(
        run_name="bench",
        master_seed=3000,
        scenario=_dummy_scenario(),
        risk=RiskConfig(
            q_max=50,
            drawdown_soft_pct=1.5,
            drawdown_hard_pct=3.0,
            max_orders_per_second=200,
            max_cancel_to_fill_ratio=50.0,
            price_collar_ticks=20,
            stale_data_ms=500,
            min_quote_dwell_ms=50,
        ),
        agent=AgentConfig(
            gamma_prior_grid=(0.01, 0.1, 1.0),
            bandit_window_sim_seconds=30,
            toxicity_theta_ticks=0.5,
            toxicity_horizon_ms=1000,
            theta_pull=0.65,
            theta_resume=0.50,
            toxicity_min_dwell_s=2.0,
            size_scaling_beta=1.0,
            ewma_vol_halflife_events=200,
            fill_rate_band_per_min=(2.0, 20.0),
        ),
        eval=EvalConfig(
            seeds_train=SeedRange(start=0, end=999),
            seeds_val=SeedRange(start=1000, end=1199),
            seeds_test=SeedRange(start=3000, end=3199),
            bootstrap_resamples=1000,
            quick_seeds=10,
            quick_scenarios=3,
            quick_episode_seconds=300,
            full_seeds=200,
            full_scenarios=8,
            full_episode_seconds=1800,
        ),
    )
