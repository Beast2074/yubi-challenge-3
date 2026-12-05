"""Property-based strategy invariants: INV-05 quote sanity & INV-09 strict causality."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.core.types import BookLevel, BookSnapshot, Side
from aegis.strategy.policy import AegisPolicy, PolicyConfig
from aegis.strategy.quoting import glft_offsets, snap_and_sanitize_quotes


def _on_tick(price: float, tick_size: float) -> bool:
    ticks = round(price / tick_size)
    return abs(price - ticks * tick_size) < 1e-8


@pytest.mark.invariant("INV-05")
@settings(max_examples=500, deadline=None)
@given(
    s_hat=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    tick_size=st.sampled_from([0.01, 0.05, 0.1]),
    q_max=st.integers(min_value=5, max_value=100),
    inv_frac=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    sigma=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    gamma=st.floats(min_value=0.01, max_value=2.0, allow_nan=False, allow_infinity=False),
    a_val=st.floats(min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False),
    k_ticks=st.floats(min_value=0.05, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_quote_sanity_invariant_inv05(
    s_hat: float,
    tick_size: float,
    q_max: int,
    inv_frac: float,
    sigma: float,
    gamma: float,
    a_val: float,
    k_ticks: float,
) -> None:
    """All rounded/sanitized GLFT quotes obey tick grid, bid < ask, positivity, and bounds."""
    inventory = int(round(inv_frac * q_max))
    k_val = k_ticks / tick_size
    d_b, d_a, _ = glft_offsets(
        inventory=inventory, sigma=sigma, gamma=gamma, a_bid=a_val, k_bid=k_val
    )
    target = snap_and_sanitize_quotes(
        s_hat=s_hat,
        delta_bid=d_b,
        delta_ask=d_a,
        inventory=inventory,
        q_max=q_max,
        lot_size=1,
        tick_size=tick_size,
        bid_lots=1,
        ask_lots=1,
        collar_ticks=50,
    )
    if target.bid_price is not None:
        assert math.isfinite(target.bid_price) and target.bid_price > 0.0
        assert _on_tick(target.bid_price, tick_size)
        assert target.bid_qty > 0
        assert inventory + target.bid_qty <= q_max
    else:
        assert target.bid_qty == 0

    if target.ask_price is not None:
        assert math.isfinite(target.ask_price) and target.ask_price > 0.0
        assert _on_tick(target.ask_price, tick_size)
        assert target.ask_qty > 0
        assert inventory - target.ask_qty >= -q_max
    else:
        assert target.ask_qty == 0

    if target.bid_price is not None and target.ask_price is not None:
        assert target.bid_price < target.ask_price


@pytest.mark.invariant("INV-05")
@pytest.mark.parametrize("empty_mode", ["both", "bid_only", "ask_only", "zero_qty"])
def test_policy_handles_degenerate_books(empty_mode: str) -> None:
    """AegisPolicy produces valid finite quotes on empty or one-sided order books."""
    policy = AegisPolicy(PolicyConfig(tick_size=0.01, initial_price=100.0))
    if empty_mode == "both":
        snap = BookSnapshot(ts_sim_ns=100_000, seq=1, bids=(), asks=())
    elif empty_mode == "bid_only":
        snap = BookSnapshot(ts_sim_ns=100_000, seq=1, bids=(BookLevel(99.95, 5),), asks=())
    elif empty_mode == "ask_only":
        snap = BookSnapshot(ts_sim_ns=100_000, seq=1, bids=(), asks=(BookLevel(100.05, 5),))
    else:
        snap = BookSnapshot(
            ts_sim_ns=100_000, seq=1, bids=(BookLevel(99.99, 0),), asks=(BookLevel(100.01, 0),)
        )
    dec = policy.decide(snap, inventory=0)
    assert dec.quote.bid_price is not None and dec.quote.ask_price is not None
    assert dec.quote.bid_price < dec.quote.ask_price
    assert math.isfinite(dec.fair_value.s_hat)


@pytest.mark.invariant("INV-09")
@settings(max_examples=200, deadline=None)
@given(
    n_prefix=st.integers(min_value=3, max_value=15),
    jump_ticks=st.integers(min_value=50, max_value=500),
)
def test_causal_no_future_leakage_inv09(n_prefix: int, jump_ticks: int) -> None:
    """Prefix decision at T is invariant to arbitrary events appended after T."""
    cfg = PolicyConfig(tick_size=0.01, initial_price=100.0)
    prefix_events: list[tuple[int, float, float, int]] = []
    px = 100.0
    for i in range(n_prefix):
        px = round(px + (0.01 if i % 2 == 0 else -0.01), 2)
        prefix_events.append(((i + 1) * 100_000_000, px - 0.01, px + 0.01, 3 + (i % 4)))

    # Policy A observes ONLY prefix up to T
    pol_a = AegisPolicy(cfg)
    for seq, (ts, b, a, q) in enumerate(prefix_events[:-1], start=1):
        snap = BookSnapshot(ts_sim_ns=ts, seq=seq, bids=(BookLevel(b, q),), asks=(BookLevel(a, q),))
        pol_a.observe_trade(ts_sim_ns=ts, side=Side.BUY if seq % 2 else Side.SELL, price=a, qty=1)
        pol_a.decide(snap, inventory=0)
    last_ts, last_b, last_a, last_q = prefix_events[-1]
    snap_t = BookSnapshot(
        ts_sim_ns=last_ts,
        seq=n_prefix,
        bids=(BookLevel(last_b, last_q),),
        asks=(BookLevel(last_a, last_q),),
    )
    dec_a = pol_a.decide(snap_t, inventory=2)

    # Policy B runs identical prefix up to T; future events exist afterwards
    pol_b = AegisPolicy(cfg)
    for seq, (ts, b, a, q) in enumerate(prefix_events[:-1], start=1):
        snap = BookSnapshot(ts_sim_ns=ts, seq=seq, bids=(BookLevel(b, q),), asks=(BookLevel(a, q),))
        pol_b.observe_trade(ts_sim_ns=ts, side=Side.BUY if seq % 2 else Side.SELL, price=a, qty=1)
        pol_b.decide(snap, inventory=0)
    dec_b = pol_b.decide(snap_t, inventory=2)

    # Mutate Policy B AFTER T with massive jump — verify decision at T already recorded matches
    future_ts = last_ts + 100_000_000
    shock = jump_ticks * 0.01
    pol_b.observe_trade(ts_sim_ns=future_ts, side=Side.BUY, price=last_a + shock, qty=500)
    pol_b.decide(
        BookSnapshot(
            ts_sim_ns=future_ts,
            seq=n_prefix + 1,
            bids=(BookLevel(last_b + shock, 100),),
            asks=(BookLevel(last_a + shock, 100),),
        ),
        inventory=2,
    )
    assert dec_a.quote == dec_b.quote
    assert dec_a.fair_value == dec_b.fair_value
    assert dec_a.intensity == dec_b.intensity


@pytest.mark.invariant("INV-09")
def test_strategy_package_has_no_oracle_world_or_wallclock_imports() -> None:
    """AST guard proving src/aegis/strategy never imports world, agents, or wall-clock APIs."""
    strategy_dir = Path(__file__).resolve().parents[2] / "src" / "aegis" / "strategy"
    forbidden_modules = {"aegis.world", "aegis.agents", "aegis.eval", "random", "time", "datetime"}
    for py_file in strategy_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(
                        alias.name == f or alias.name.startswith(f + ".") for f in forbidden_modules
                    ), f"Forbidden import {alias.name} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(
                    node.module == f or node.module.startswith(f + ".") for f in forbidden_modules
                ), f"Forbidden from-import {node.module} in {py_file.name}"
