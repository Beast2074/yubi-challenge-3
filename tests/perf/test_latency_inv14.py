"""Latency & throughput SLA tests verifying INV-14 (GC disabled, Numba warmed)."""

from __future__ import annotations

import pytest

from aegis.eval.latency_bench import default_bench_config, run_latency_benchmark


@pytest.mark.invariant("INV-14")
def test_hot_path_latency_and_engine_throughput_inv14() -> None:
    """Decision p99 < 500 us and full-fidelity Arena > 20k events/s cleanly."""
    cfg = default_bench_config()
    res = run_latency_benchmark(cfg, book_orders=20_000, arena_events=20_000, policy_iters=2_000)
    assert res.book_only_orders_per_s >= 50_000.0
    assert res.arena_full_events_per_s >= 20_000.0
    assert res.policy_step_p99_us < 500.0
    assert res.policy_step_p50_us < 200.0
