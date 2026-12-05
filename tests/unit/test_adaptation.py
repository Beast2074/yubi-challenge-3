"""Unit and property tests for Phase P6 Bandit, CUSUM reset, PI controller & non-bypass."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from aegis.agents.aegis_agent import AegisAgent
from aegis.agents.base import CancelAction, PublicMarketView, SubmitAction
from aegis.core.config import AegisConfig
from aegis.core.types import BookLevel, BookSnapshot, KillSwitchState, Side
from aegis.strategy.bandit import (
    DEFAULT_ARMS,
    AdaptiveController,
    ContextualThompsonBandit,
    FillRatePIController,
    classify_regime,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_contextual_bandit_regret_and_strict_window_boundaries() -> None:
    """Thompson bandit outperforms uniform random and never switches mid-window."""
    rng = np.random.default_rng(123)
    bandit = ContextualThompsonBandit(
        rng,
        window_sim_seconds=10,
        discount=0.90,
        cusum_slack=0.3,
        cusum_threshold=1.5,
    )
    true_means = np.array([-0.5, 0.0, 0.2, 1.4, -0.3])
    cum_reward = 0.0
    best_reward = 0.0

    # Inside window [0, 10s), arm cannot change
    init_arm = bandit.current_arm.arm_id
    changed = bandit.on_window_boundary(
        ts_sim_ns=5_000_000_000,
        reward=2.0,
        window_mean_markout_ticks=0.0,
        new_regime="NORMAL",
    )
    assert not changed
    assert bandit.current_arm.arm_id == init_arm

    for w in range(1, 80):
        t_ns = w * 10_000_000_000
        chosen = bandit.current_arm.arm_id
        r = float(true_means[chosen] + rng.normal(0.0, 0.35))
        cum_reward += r
        best_reward += float(np.max(true_means))
        fired = bandit.on_window_boundary(
            ts_sim_ns=t_ns,
            reward=r,
            window_mean_markout_ticks=0.1,
            new_regime="NORMAL",
        )
        assert fired

    uniform_mean = float(np.mean(true_means)) * 79
    assert cum_reward > uniform_mean + 20.0
    # Best arm (arm 3) should have highest selection count
    assert bandit.arm_selection_counts[3] > bandit.arm_selection_counts[0]


def test_cusum_detects_markout_shift_and_triggers_reset() -> None:
    """CUSUM detects sudden adverse shift strictly at window boundary and resets posteriors."""
    rng = np.random.default_rng(7)
    bandit = ContextualThompsonBandit(
        rng,
        window_sim_seconds=30,
        cusum_slack=0.25,
        cusum_threshold=1.2,
    )
    # Build stable positive regime over first 10 windows
    for w in range(1, 11):
        bandit.on_window_boundary(
            ts_sim_ns=w * 30_000_000_000,
            reward=1.0,
            window_mean_markout_ticks=0.2,
            new_regime="CALM",
        )
    resets_before = bandit.cusum_resets

    # Inject sharp markout regime shift strictly across next windows
    for w in range(11, 20):
        bandit.on_window_boundary(
            ts_sim_ns=w * 30_000_000_000,
            reward=-1.5,
            window_mean_markout_ticks=-2.5,
            new_regime="STRESSED",
        )
    assert bandit.cusum_resets > resets_before
    assert bandit.current_regime == "STRESSED"


def test_fill_rate_pi_controller_prevents_starvation_and_deadzone() -> None:
    """PI tightens on zero fill rate, engages uptime floor, and widens above upper band."""
    pi = FillRatePIController(band_per_min=(2.0, 20.0), uptime_floor=0.70)
    for _ in range(25):
        pi.record_step_uptime(quoting_active=False)
    # Low fills -> tightens toward min_mult and activates uptime floor
    m_low = pi.update_window(fills_in_window=0, window_seconds=30.0)
    assert m_low < 1.0
    assert pi.enforce_uptime_floor()

    # Healthy fill rate inside [2, 20]/min stays cleanly bounded
    m_mid = pi.update_window(fills_in_window=5, window_seconds=30.0)  # 10/min
    assert 0.75 <= m_mid <= 1.85

    # High fill rate (> 20/min) widens spreads
    for _ in range(8):
        m_high = pi.update_window(fills_in_window=30, window_seconds=30.0)  # 60/min
    assert m_high > 1.15
    assert classify_regime(vol_ratio=2.0, p_tox_max=0.3, spread_z=0.0) == "STRESSED"
    assert classify_regime(vol_ratio=0.7, p_tox_max=0.1, spread_z=0.0) == "CALM"


def test_risk_governor_cannot_be_bypassed_by_bandit_or_pi_uptime_floor() -> None:
    """RiskGovernor still enforces hard caps even when bandit & PI uptime floor engage."""
    cfg = AegisConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs" / "quick.yaml").read_text(encoding="utf-8"))
    )
    cfg = cfg.model_copy(update={"risk": cfg.risk.model_copy(update={"q_max": 10})})
    agent = AegisAgent(
        "subject",
        np.random.default_rng(42),
        config=cfg,
        enable_bandit=True,
        enable_pi=True,
    )
    # Force most aggressive arm + active PI uptime floor
    agent.controller.bandit.current_arm = DEFAULT_ARMS[0]
    agent.controller.pi.spread_mult = 0.75
    for _ in range(30):
        agent.controller.pi.record_step_uptime(quoting_active=False)
    assert agent.controller.pi.enforce_uptime_floor()

    # Drive ledger inventory to +q_max (10): RiskGovernor blocks BUY despite uptime floor.
    agent.ledger.inventory = 10
    snap = BookSnapshot(
        ts_sim_ns=1_000_000_000,
        seq=1,
        bids=(BookLevel(99.99, 5),),
        asks=(BookLevel(100.01, 5),),
    )
    view_qmax = PublicMarketView(
        ts_sim_ns=1_000_000_000,
        tick_size=0.01,
        lot_size=1,
        best_bid=99.99,
        best_ask=100.01,
        mid_price=100.00,
        last_mid_price=100.00,
        snapshot=snap,
        inventory=10,
        cash=-1000.0,
        resting_orders=(),
    )
    actions_qmax = agent.on_step(1_000_000_000, view_qmax)
    submits_buy = [
        a for a in actions_qmax if isinstance(a, SubmitAction) and a.order.side == Side.BUY
    ]
    assert submits_buy == []

    # Now breach hard drawdown -> RiskGovernor MUST HALT irreversibly despite PI uptime floor!
    agent.ledger.cash = -5000.0  # -4% drawdown (> 3% hard_pct)
    actions_halt = agent.on_step(
        2_000_000_000,
        PublicMarketView(
            ts_sim_ns=2_000_000_000,
            tick_size=0.01,
            lot_size=1,
            best_bid=99.99,
            best_ask=100.01,
            mid_price=100.00,
            last_mid_price=100.00,
            snapshot=BookSnapshot(ts_sim_ns=2_000_000_000, seq=2, bids=snap.bids, asks=snap.asks),
            inventory=10,
            cash=-5000.0,
            resting_orders=(),
        ),
    )
    assert agent.gov_state.kill_switch.state == KillSwitchState.HALT
    non_cancel_buys = [
        a
        for a in actions_halt
        if not isinstance(a, CancelAction)
        and isinstance(a, SubmitAction)
        and a.order.side == Side.BUY
    ]
    assert non_cancel_buys == []
    assert isinstance(agent.controller, AdaptiveController)
