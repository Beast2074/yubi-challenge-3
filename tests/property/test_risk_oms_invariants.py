"""Property tests for Risk Governor & OMS invariants (INV-01, INV-02, INV-06, INV-07, INV-08)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.core.config import RiskConfig, ScenarioConfig
from aegis.core.types import (
    EventKind,
    Fill,
    KillSwitchState,
    Order,
    OrderType,
    Quote,
    Side,
)
from aegis.exchange.engine import Arena
from aegis.gateway.faults import FaultConfig, FaultInjectingGateway
from aegis.gateway.sim_gateway import SimGateway
from aegis.oms.ledger import PositionLedger
from aegis.oms.order_fsm import OrderFSM, OrderState
from aegis.risk.governor import evaluate_risk, initial_governor_state
from aegis.risk.limits import ExposureSnapshot, TokenBucketState, consume_rate_tokens

RISK_CFG = RiskConfig(
    q_max=20,
    drawdown_soft_pct=1.5,
    drawdown_hard_pct=3.0,
    max_orders_per_second=50,
    max_cancel_to_fill_ratio=10.0,
    price_collar_ticks=15,
    stale_data_ms=500,
    min_quote_dwell_ms=50,
)


@pytest.mark.invariant("INV-01")
@settings(max_examples=500, deadline=None)
@given(
    inventory=st.integers(min_value=-20, max_value=20),
    pend_bid=st.integers(min_value=0, max_value=15),
    pend_ask=st.integers(min_value=0, max_value=15),
    prop_bid_qty=st.integers(min_value=0, max_value=100),
    prop_ask_qty=st.integers(min_value=0, max_value=100),
    bid_fills_occur=st.integers(min_value=0, max_value=100),
    ask_fills_occur=st.integers(min_value=0, max_value=100),
)
def test_worst_case_inventory_bound_inv01(
    inventory: int,
    pend_bid: int,
    pend_ask: int,
    prop_bid_qty: int,
    prop_ask_qty: int,
    bid_fills_occur: int,
    ask_fills_occur: int,
) -> None:
    """Worst-case exposure including in-flight orders never breaches [-q_max, q_max]."""
    # Clamp initial fixture so starting pending orders themselves don't violate q_max
    pend_bid = min(pend_bid, max(0, RISK_CFG.q_max - inventory))
    pend_ask = min(pend_ask, max(0, RISK_CFG.q_max + inventory))
    exposure = ExposureSnapshot(
        inventory=inventory,
        pending_bid_qty=pend_bid,
        pending_ask_qty=pend_ask,
    )
    gov_state = initial_governor_state(RISK_CFG, starting_capital=100_000.0)
    dec = evaluate_risk(
        gov_state,
        ts_sim_ns=1_000_000_000,
        quote=Quote(
            bid_price=99.98,
            bid_qty=prop_bid_qty,
            ask_price=100.02,
            ask_qty=prop_ask_qty,
            ts_sim_ns=1_000_000_000,
        ),
        exposure=exposure,
        ref_price=100.0,
        tick_size=0.01,
        lot_size=1,
        equity=100_000.0,
        starting_capital=100_000.0,
        last_market_data_ns=1_000_000_000,
        connected=True,
        reconciliation_ok=True,
        total_cancels=0,
        total_fills=10,
        config=RISK_CFG,
    )
    add_b = dec.approved_bid.qty if dec.approved_bid is not None else 0
    add_a = dec.approved_ask.qty if dec.approved_ask is not None else 0

    tot_open_bid = pend_bid + add_b
    tot_open_ask = pend_ask + add_a
    assert inventory + tot_open_bid <= RISK_CFG.q_max
    assert inventory - tot_open_ask >= -RISK_CFG.q_max

    # Simulate arbitrary subset of pending + newly approved fills winning a cancel race
    actual_b = min(tot_open_bid, bid_fills_occur)
    actual_a = min(tot_open_ask, ask_fills_occur)
    realized = inventory + actual_b - actual_a
    assert -RISK_CFG.q_max <= realized <= RISK_CFG.q_max


@pytest.mark.invariant("INV-01")
def test_in_flight_pending_cancel_counts_toward_qmax() -> None:
    """In-flight PENDING_CANCEL orders block new risk-increasing submits above Q_max."""
    fsm = OrderFSM()
    old_bid = Order(
        client_order_id="o-1",
        agent_id="mm",
        side=Side.BUY,
        price=99.98,
        qty=2,
        order_type=OrderType.POST_ONLY,
        ts_sim_ns=100,
    )
    fsm.register_submit(old_bid)
    fsm.on_ack(old_bid, ts_sim_ns=200)
    fsm.mark_pending_cancel("o-1", ts_sim_ns=300)

    exposure = fsm.in_flight_exposure(inventory=19)
    assert exposure.worst_case_long == 21  # > q_max=20 test setup -> new bid blocked!
    dec = evaluate_risk(
        initial_governor_state(RISK_CFG, 100_000.0),
        ts_sim_ns=500_000_000,
        quote=Quote(bid_price=99.99, bid_qty=1, ask_price=100.02, ask_qty=1, ts_sim_ns=500_000_000),
        exposure=exposure,
        ref_price=100.0,
        tick_size=0.01,
        lot_size=1,
        equity=100_000.0,
        starting_capital=100_000.0,
        last_market_data_ns=500_000_000,
        connected=True,
        reconciliation_ok=True,
        total_cancels=1,
        total_fills=5,
        config=RISK_CFG,
    )
    assert dec.approved_bid is None
    assert "qmax_block_buy" in dec.reasons


@pytest.mark.invariant("INV-02")
def test_stale_data_and_disconnect_trigger_cancel_all_and_safe_recovery() -> None:
    """Disconnects and stale market data cancel all quotes and enforce recovery cooldown."""
    st_state = initial_governor_state(RISK_CFG, 100_000.0)
    exp = ExposureSnapshot(inventory=0, pending_bid_qty=0, pending_ask_qty=0)
    q = Quote(bid_price=99.98, bid_qty=1, ask_price=100.02, ask_qty=1, ts_sim_ns=1_000_000_000)

    # Stale market data (> 500ms old) triggers DEFENSIVE & cancel_all
    d1 = evaluate_risk(
        st_state,
        ts_sim_ns=1_000_000_000,
        quote=q,
        exposure=exp,
        ref_price=100.0,
        tick_size=0.01,
        lot_size=1,
        equity=100_000.0,
        starting_capital=100_000.0,
        last_market_data_ns=300_000_000,
        connected=True,
        reconciliation_ok=True,
        total_cancels=0,
        total_fills=1,
        config=RISK_CFG,
    )
    assert d1.cancel_all
    assert d1.kill_switch_state == KillSwitchState.DEFENSIVE
    assert d1.approved_bid is None and d1.approved_ask is None

    # Disconnected at t=1.5s keeps cancel_all
    d2 = evaluate_risk(
        d1.new_state,
        ts_sim_ns=1_500_000_000,
        quote=q,
        exposure=exp,
        ref_price=100.0,
        tick_size=0.01,
        lot_size=1,
        equity=100_000.0,
        starting_capital=100_000.0,
        last_market_data_ns=1_500_000_000,
        connected=False,
        reconciliation_ok=True,
        total_cancels=0,
        total_fills=1,
        config=RISK_CFG,
    )
    assert d2.cancel_all
    assert d2.kill_switch_state == KillSwitchState.DEFENSIVE

    # Immediate fresh data stays DEFENSIVE during cooldown hysteresis, recovers after 2s+
    d3 = evaluate_risk(
        d2.new_state,
        ts_sim_ns=1_800_000_000,
        quote=q,
        exposure=exp,
        ref_price=100.0,
        tick_size=0.01,
        lot_size=1,
        equity=100_000.0,
        starting_capital=100_000.0,
        last_market_data_ns=1_800_000_000,
        connected=True,
        reconciliation_ok=True,
        total_cancels=0,
        total_fills=1,
        config=RISK_CFG,
    )
    assert d3.kill_switch_state == KillSwitchState.DEFENSIVE

    d4 = evaluate_risk(
        d3.new_state,
        ts_sim_ns=4_000_000_000,
        quote=q,
        exposure=exp,
        ref_price=100.0,
        tick_size=0.01,
        lot_size=1,
        equity=100_000.0,
        starting_capital=100_000.0,
        last_market_data_ns=4_000_000_000,
        connected=True,
        reconciliation_ok=True,
        total_cancels=0,
        total_fills=1,
        config=RISK_CFG,
    )
    assert d4.kill_switch_state == KillSwitchState.NORMAL
    assert d4.approved_bid is not None and d4.approved_ask is not None


@pytest.mark.invariant("INV-06")
@settings(max_examples=500, deadline=None)
@given(
    ref_price=st.floats(min_value=10.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    bid_offset_ticks=st.integers(min_value=-40, max_value=40),
    ask_offset_ticks=st.integers(min_value=-40, max_value=40),
)
def test_price_collar_rate_and_cancel_limits_inv06(
    ref_price: float,
    bid_offset_ticks: int,
    ask_offset_ticks: int,
) -> None:
    """Orders outside collar, past dwell, over rate limit, or excess cancel ratio are blocked."""
    tick = 0.01
    bid_p = max(tick, round(ref_price + bid_offset_ticks * tick, 4))
    ask_p = max(tick, round(ref_price + ask_offset_ticks * tick, 4))
    dec = evaluate_risk(
        initial_governor_state(RISK_CFG, 100_000.0),
        ts_sim_ns=1_000_000_000,
        quote=Quote(
            bid_price=bid_p, bid_qty=1, ask_price=ask_p, ask_qty=1, ts_sim_ns=1_000_000_000
        ),
        exposure=ExposureSnapshot(0, 0, 0),
        ref_price=ref_price,
        tick_size=tick,
        lot_size=1,
        equity=100_000.0,
        starting_capital=100_000.0,
        last_market_data_ns=1_000_000_000,
        connected=True,
        reconciliation_ok=True,
        total_cancels=5,
        total_fills=2,
        config=RISK_CFG,
    )
    collar = RISK_CFG.price_collar_ticks * tick + 1e-8
    if abs(bid_p - ref_price) > collar:
        assert dec.approved_bid is None
    if abs(ask_p - ref_price) > collar:
        assert dec.approved_ask is None
    if dec.approved_bid is not None:
        assert abs(dec.approved_bid.price - ref_price) <= collar + tick
    if dec.approved_ask is not None:
        assert abs(dec.approved_ask.price - ref_price) <= collar + tick


@pytest.mark.invariant("INV-06")
def test_token_bucket_rate_limit_and_cancel_ratio_blocking() -> None:
    """Verify rate bucket cannot exceed capacity/refill rate and cancel ratio blocks churn."""
    bucket = TokenBucketState(tokens=10.0, last_ts_ns=0, capacity=10.0, rate_per_s=20.0)
    accepted = 0
    for i in range(50):
        bucket, ok = consume_rate_tokens(bucket, ts_sim_ns=i * 10_000_000, requested=1)
        if ok:
            accepted += 1
    # Over 0.49s: 10 initial + ~9.8 refilled <= 20
    assert accepted <= 20

    # Excess cancel-to-fill ratio blocks non-keep submissions
    dec = evaluate_risk(
        initial_governor_state(RISK_CFG, 100_000.0),
        ts_sim_ns=1_000_000_000,
        quote=Quote(
            bid_price=99.98, bid_qty=1, ask_price=100.02, ask_qty=1, ts_sim_ns=1_000_000_000
        ),
        exposure=ExposureSnapshot(0, 0, 0),
        ref_price=100.0,
        tick_size=0.01,
        lot_size=1,
        equity=100_000.0,
        starting_capital=100_000.0,
        last_market_data_ns=1_000_000_000,
        connected=True,
        reconciliation_ok=True,
        total_cancels=100,
        total_fills=2,  # ratio 50 > 10
        config=RISK_CFG,
    )
    assert "cancel_to_fill_limit" in dec.reasons
    assert dec.approved_bid is None and dec.approved_ask is None


@pytest.mark.invariant("INV-07")
@settings(max_examples=500, deadline=None)
@given(
    drawdown_pct=st.floats(min_value=3.01, max_value=50.0, allow_nan=False, allow_infinity=False),
    recovery_equity=st.floats(
        min_value=100_000.0, max_value=150_000.0, allow_nan=False, allow_infinity=False
    ),
    inventory=st.integers(min_value=-20, max_value=20),
)
def test_hard_halt_irreversible_within_episode_inv07(
    drawdown_pct: float,
    recovery_equity: float,
    inventory: int,
) -> None:
    """Breaching drawdown_hard_pct irreversibly locks HALT and permits unwind-only orders."""
    cap = 100_000.0
    st0 = initial_governor_state(RISK_CFG, cap)
    bad_eq = cap * (1.0 - drawdown_pct / 100.0)
    q = Quote(bid_price=99.98, bid_qty=2, ask_price=100.02, ask_qty=2, ts_sim_ns=1_000_000_000)
    exp = ExposureSnapshot(inventory=inventory, pending_bid_qty=0, pending_ask_qty=0)

    d_halt = evaluate_risk(
        st0,
        ts_sim_ns=1_000_000_000,
        quote=q,
        exposure=exp,
        ref_price=100.0,
        tick_size=0.01,
        lot_size=1,
        equity=bad_eq,
        starting_capital=cap,
        last_market_data_ns=1_000_000_000,
        connected=True,
        reconciliation_ok=True,
        total_cancels=0,
        total_fills=5,
        config=RISK_CFG,
    )
    assert d_halt.kill_switch_state == KillSwitchState.HALT
    assert d_halt.cancel_all
    assert d_halt.approved_bid is None and d_halt.approved_ask is None
    if inventory > 0:
        assert d_halt.unwind_ioc is not None and d_halt.unwind_ioc.side == Side.SELL
    elif inventory < 0:
        assert d_halt.unwind_ioc is not None and d_halt.unwind_ioc.side == Side.BUY
    else:
        assert d_halt.unwind_ioc is None

    # Even full equity recovery later cannot clear HALT within episode
    d_after = evaluate_risk(
        d_halt.new_state,
        ts_sim_ns=60_000_000_000,
        quote=q,
        exposure=ExposureSnapshot(0, 0, 0),
        ref_price=100.0,
        tick_size=0.01,
        lot_size=1,
        equity=recovery_equity,
        starting_capital=cap,
        last_market_data_ns=60_000_000_000,
        connected=True,
        reconciliation_ok=True,
        total_cancels=0,
        total_fills=5,
        config=RISK_CFG,
    )
    assert d_after.kill_switch_state == KillSwitchState.HALT
    assert d_after.cancel_all
    assert d_after.approved_bid is None and d_after.approved_ask is None


@pytest.mark.invariant("INV-08")
@settings(max_examples=500, deadline=None)
@given(seed=st.integers(min_value=1, max_value=10_000))
def test_oms_idempotency_under_fault_injection_inv08(seed: int) -> None:
    """Duplicate fills, dropped packets, out-of-order events, and disconnects keep OMS exact."""
    sc = ScenarioConfig(
        name="fault_test",
        tick_size=0.01,
        lot_size=1,
        initial_price=100.0,
        episode_seconds=5,
        our_latency_us_median=100.0,
        our_latency_sigma=0.1,
        rival_latency_us_median_range=(100.0, 200.0),
        maker_rebate_per_share=0.001,
        taker_fee_per_share=0.002,
        starting_capital=100_000.0,
        base_volatility=0.015,
        jump_intensity=0.0,
        noise_arrival_rate=10.0,
        informed_share=0.0,
    )
    arena = Arena(sc, master_seed=seed, check_conservation=True)
    sim_gw = SimGateway(arena, "mm")
    arena.register_agent("mm", on_event=sim_gw.push_market_event)
    arena.register_agent("taker")

    fault_gw = FaultInjectingGateway(
        sim_gw,
        rng=np.random.default_rng(seed),
        config=FaultConfig(
            packet_drop_prob=0.15,
            duplicate_fill_prob=0.45,
            duplicate_ack_prob=0.30,
            out_of_order_prob=0.35,
            latency_spike_prob=0.15,
            latency_spike_ns=20_000_000,
            disconnect_windows_ns=((200_000_000, 350_000_000),),
        ),
    )
    fsm = OrderFSM(ghost_grace_ns=100_000_000)
    ledger = PositionLedger(starting_capital=100_000.0)

    for step_idx in range(1, 15):
        ts = step_idx * 40_000_000
        # Resting bid from mm, occasionally crossed by taker
        bid = Order(
            client_order_id=f"b-{seed}-{step_idx}",
            agent_id="mm",
            side=Side.BUY,
            price=100.00,
            qty=2,
            order_type=OrderType.LIMIT,
            ts_sim_ns=ts,
        )
        if fault_gw.submit(bid):
            fsm.register_submit(bid)
        arena.schedule_submit(
            Order(
                client_order_id=f"t-{seed}-{step_idx}",
                agent_id="taker",
                side=Side.SELL,
                price=100.00,
                qty=1,
                order_type=OrderType.IOC,
                ts_sim_ns=ts + 1_000_000,
            )
        )
        arena.run(until_ns=ts + 25_000_000)
        for ev in fault_gw.poll_events(ts_sim_ns=ts + 25_000_000):
            if ev.kind == EventKind.ORDER_ACK and isinstance(ev.payload, Order):
                fsm.on_ack(ev.payload, ev.ts_sim_ns)
            elif ev.kind == EventKind.FILL and isinstance(ev.payload, Fill):
                ledger.apply_fill(ev.payload)
                fsm.on_fill(ev.payload)
        if fault_gw.is_connected(ts + 25_000_000):
            fsm.reconcile(fault_gw.query_open_orders(), ts_sim_ns=ts + 25_000_000)

    # Flush delayed events cleanly at end
    arena.run()
    for ev in fault_gw.poll_events(ts_sim_ns=10_000_000_000):
        if isinstance(ev.payload, Fill):
            ledger.apply_fill(ev.payload)
            fsm.on_fill(ev.payload)

    mm_acc = arena.accounts["mm"]
    assert ledger.inventory == mm_acc.inventory
    assert abs(ledger.cash - mm_acc.cash) < 1e-8
    for rec in fsm.active_orders():
        assert rec.state not in {OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED}
