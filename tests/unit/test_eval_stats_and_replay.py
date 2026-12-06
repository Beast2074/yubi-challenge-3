"""Unit & parity tests for P7 statistics, Holm-Bonferroni, ReplayGateway & League."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import wilcoxon

from aegis.eval.league import run_league_suite
from aegis.eval.metrics import EpisodeSummary, aggregate_episodes
from aegis.eval.runner import load_base_config, run_replay_verification
from aegis.eval.stats import holm_bonferroni, paired_bootstrap_ci, wilcoxon_signed_rank


def test_wilcoxon_signed_rank_matches_scipy_asymptotic() -> None:
    """Verify pure-NumPy Wilcoxon agrees tightly with scipy.stats.wilcoxon on untied/tied data."""
    rng = np.random.default_rng(123)
    a = rng.normal(1.2, 2.0, size=40)
    b = rng.normal(0.1, 2.0, size=40)
    w_np, p_np = wilcoxon_signed_rank(a, b)
    res_sp = wilcoxon(a - b, zero_method="wilcox", correction=False, method="asymptotic")
    assert w_np == pytest.approx(float(res_sp.statistic), rel=1e-9, abs=1e-9)
    assert p_np == pytest.approx(float(res_sp.pvalue), rel=1e-9, abs=1e-9)

    # Check ties & zeros handling cleanly
    x = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 0.0, 5.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    y = np.array([0.0, 1.0, 1.0, 1.0, 4.0, 0.0, 2.0, 2.0, 1.0, 3.0, 2.0, 2.0])
    w2, p2 = wilcoxon_signed_rank(x, y)
    res_sp2 = wilcoxon(x - y, zero_method="wilcox", correction=False, method="asymptotic")
    assert w2 == pytest.approx(float(res_sp2.statistic), rel=1e-9, abs=1e-9)
    assert p2 == pytest.approx(float(res_sp2.pvalue), rel=1e-9, abs=1e-9)


def test_bootstrap_ci_and_holm_bonferroni() -> None:
    """Verify paired bootstrap CI captures positive mean diff and Holm step-down monotonicity."""
    a = [10.0, 12.0, 11.0, 14.0, 13.0, 15.0, 9.0, 11.5]
    b = [1.0, 2.0, 1.5, 3.0, 2.5, 4.0, 0.5, 1.0]
    mean_d, med_d, lo, hi = paired_bootstrap_ci(a, b, n_resamples=2000, seed=42)
    assert mean_d > 8.0 and med_d > 8.0
    assert lo > 0.0 and lo <= mean_d <= hi

    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert adj[0] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.09)
    assert adj[1] == pytest.approx(0.09)
    assert adj[3] == pytest.approx(0.20)


def test_replay_gateway_exact_and_conservative_fill_models() -> None:
    """ReplayGateway is deterministic and conservative mode strictly honors queue ahead."""
    from aegis.core.types import BookLevel, BookSnapshot, Fill, Order, OrderType, Side
    from aegis.gateway.replay_gateway import ReplayFillModel, ReplayFrame, ReplayGateway

    cfg = load_base_config()
    res = run_replay_verification(cfg)
    assert res["exact_deterministic"] is True
    assert res["conservative_le_exact"] is True
    assert int(res["exact_fills"]) > 0  # type: ignore[arg-type]

    # Queue-ahead test: resting bid at 99.99 sees 10 shares ahead on snap, trade volume = 6
    frames = [
        ReplayFrame(
            ts_sim_ns=1_000,
            snapshot=BookSnapshot(
                ts_sim_ns=1_000,
                seq=1,
                bids=(BookLevel(99.99, 10),),
                asks=(BookLevel(100.01, 10),),
            ),
            trades=(),
        ),
        ReplayFrame(
            ts_sim_ns=2_000,
            snapshot=BookSnapshot(
                ts_sim_ns=2_000,
                seq=2,
                bids=(BookLevel(99.99, 4),),
                asks=(BookLevel(100.01, 10),),
            ),
            trades=((Side.SELL, 99.99, 6),),
        ),
    ]
    gw_ex = ReplayGateway(agent_id="mm", frames=frames, fill_model=ReplayFillModel.EXACT)
    gw_co = ReplayGateway(agent_id="mm", frames=frames, fill_model=ReplayFillModel.CONSERVATIVE)
    for gw in (gw_ex, gw_co):
        gw.step_to(1_000)
        gw.submit(
            Order(
                client_order_id="q-test",
                agent_id="mm",
                side=Side.BUY,
                price=99.99,
                qty=2,
                order_type=OrderType.POST_ONLY,
                ts_sim_ns=1_000,
            )
        )
        gw.step_to(2_000)
    ex_fills = [ev.payload for ev in gw_ex.poll_events() if isinstance(ev.payload, Fill)]
    co_fills = [ev.payload for ev in gw_co.poll_events() if isinstance(ev.payload, Fill)]
    assert len(ex_fills) == 1 and ex_fills[0].qty == 2
    assert len(co_fills) == 0  # 6 <= 10 queue ahead -> zero conservative fill


def test_metrics_aggregation_and_league_smoke() -> None:
    """Aggregate episodes cleanly and execute multi-maker rival league smoke episode."""
    eps = [
        EpisodeSummary(
            "A5",
            "calm",
            s,
            60,
            float(s),
            2.0,
            0.1,
            0,
            3,
            20,
            40,
            2.0,
            0.01,
            0.02,
            0.03,
            95.0,
            "NORMAL",
            "TIER1_ONLINE",
            0.03,
            "j",
            "st",
        )
        for s in (1, 2, 3)
    ]
    grp = aggregate_episodes("A5", "calm", eps)
    assert grp.mean_pnl == pytest.approx(2.0)
    assert grp.profitable_seed_frac == pytest.approx(1.0)

    cfg = load_base_config()
    standings = run_league_suite(cfg, [cfg.scenario], [2000, 2001], episode_seconds=20)
    names = {s.agent_name for s in standings}
    assert "aegis_a5" in names
    assert any("rival_" in n for n in names)


def test_git_sha_handles_missing_git_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    """_git_sha falls back safely without crashing when git executable is absent in Docker."""
    import subprocess

    from aegis.eval import runner_audits

    monkeypatch.delenv("AEGIS_GIT_SHA", raising=False)

    def _missing(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", _missing)
    sha = runner_audits.git_sha()
    assert isinstance(sha, str) and len(sha) > 0

    monkeypatch.setenv("AEGIS_GIT_SHA", "deadbeef1234")
    assert runner_audits.git_sha() == "deadbeef1234"
