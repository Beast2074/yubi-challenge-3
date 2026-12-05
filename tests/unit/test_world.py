"""Unit tests for fundamental jump-diffusion, Hawkes/Poisson flow, and scenario YAMLs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from aegis.core.config import ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.world.flow import HawkesProcess, generate_poisson_arrivals_ns
from aegis.world.fundamental import SECONDS_PER_SESSION, simulate_fundamental

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_hawkes_empirical_rate_and_clustering_match_theory() -> None:
    """Hawkes arrival rate and Fano clustering factor must match analytical theory."""
    proc = HawkesProcess(mu=4.0, alpha=5.0, beta=10.0)
    assert proc.branching_ratio == pytest.approx(0.5)
    assert proc.theoretical_mean_rate == pytest.approx(8.0)
    assert proc.theoretical_fano_factor == pytest.approx(4.0)

    horizon_s = 600
    horizon_ns = horizon_s * 1_000_000_000
    streams = RngStreams(101)
    times_ns = proc.simulate_ns(horizon_ns, streams.spawn("hawkes"))

    assert np.all(np.diff(times_ns) > 0)
    empirical_rate = times_ns.shape[0] / horizon_s
    # Within 12% of theoretical rate 8.0 / s on 600s sample
    assert abs(empirical_rate - proc.theoretical_mean_rate) < 0.12 * proc.theoretical_mean_rate

    # Bin counts per 1-second bucket must exhibit strong over-dispersion (Fano > 1.5 vs Poisson ~1)
    bins = np.bincount((times_ns // 1_000_000_000).astype(np.int64), minlength=horizon_s)
    fano = float(np.var(bins, ddof=1) / np.mean(bins))
    assert fano > 1.8, f"Expected over-dispersed Hawkes clustering Fano > 1.8, got {fano:.2f}"


def test_poisson_arrivals_rate_and_dispersion() -> None:
    """Poisson arrivals are strictly increasing and match expected rate and ~1.0 Fano."""
    horizon_s = 400
    rate = 12.0
    times_ns = generate_poisson_arrivals_ns(
        rate, horizon_s * 1_000_000_000, RngStreams(55).spawn("poisson")
    )
    assert np.all(np.diff(times_ns) > 0)
    empirical_rate = times_ns.shape[0] / horizon_s
    assert abs(empirical_rate - rate) < 0.08 * rate
    bins = np.bincount((times_ns // 1_000_000_000).astype(np.int64), minlength=horizon_s)
    fano = float(np.var(bins, ddof=1) / np.mean(bins))
    assert 0.75 <= fano <= 1.30


def test_fundamental_jump_diffusion_and_regime_switching() -> None:
    """Fundamental remains strictly positive, switches regimes, and matches volatility scale."""
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "scenarios" / "regime_switching.yaml").read_text(encoding="utf-8")
    )
    scenario = ScenarioConfig.model_validate(raw)
    path_a = simulate_fundamental(
        scenario, RngStreams(12).spawn("f"), horizon_ns=300 * 1_000_000_000, step_ms=10
    )
    path_b = simulate_fundamental(
        scenario, RngStreams(12).spawn("f"), horizon_ns=300 * 1_000_000_000, step_ms=10
    )

    assert np.array_equal(path_a.values, path_b.values)
    assert np.all(path_a.values > 0.0)
    assert set(np.unique(path_a.regimes).tolist()) == {0, 1}

    # Check non-jump log-returns variance in calm regime (regime == 0) matches base_volatility
    dt_s = 0.01
    log_rets = np.diff(np.log(path_a.values))
    mask = (path_a.regimes[:-1] == 0) & (path_a.jump_sizes_ticks[1:] == 0.0)
    calm_std = float(np.std(log_rets[mask])) / math.sqrt(dt_s)
    expected_calm = scenario.base_volatility / math.sqrt(SECONDS_PER_SESSION)
    assert 0.6 * expected_calm <= calm_std <= 1.5 * expected_calm


def test_all_eight_scenario_yamls_validate() -> None:
    """All eight evaluation scenario YAML files must validate under ScenarioConfig."""
    expected = {
        "calm.yaml",
        "volatile.yaml",
        "high_informed.yaml",
        "momentum_ignition.yaml",
        "quote_stuffing.yaml",
        "regime_switching.yaml",
        "ood_stress.yaml",
        "toxicity_camouflage.yaml",
    }
    scen_dir = REPO_ROOT / "configs" / "scenarios"
    found = {p.name for p in scen_dir.glob("*.yaml")}
    assert expected.issubset(found)
    for fname in sorted(expected):
        raw = yaml.safe_load((scen_dir / fname).read_text(encoding="utf-8"))
        cfg = ScenarioConfig.model_validate(raw)
        assert cfg.name == fname.removesuffix(".yaml")


def test_world_episode_with_rivals_and_baselines_is_deterministic() -> None:
    """Full world simulation with rivals + adversaries runs cleanly and deterministically."""
    from aegis.agents.arena_sim import run_world_episode
    from aegis.agents.baselines import FixedASMM, SymmetricMM

    raw = yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "ood_stress.yaml").read_text())
    scenario = ScenarioConfig.model_validate(raw)

    res_a = run_world_episode(
        scenario,
        master_seed=1001,
        subject_agent=SymmetricMM("subject", RngStreams(1001).spawn("sub")),
        episode_seconds=15,
    )
    res_b = run_world_episode(
        scenario,
        master_seed=1001,
        subject_agent=SymmetricMM("subject", RngStreams(1001).spawn("sub")),
        episode_seconds=15,
    )
    assert res_a.journal_hash == res_b.journal_hash
    assert res_a.state_hash == res_b.state_hash
    assert res_a.fill_count > 0

    res_as = run_world_episode(
        scenario,
        master_seed=1002,
        subject_agent=FixedASMM("subject", RngStreams(1002).spawn("sub")),
        episode_seconds=15,
    )
    assert res_as.fill_count > 0


def test_ood_stress_and_agent_yaml_configs() -> None:
    """Confirm ood_stress parameters exceed ID ranges and YAML rosters validate."""
    from aegis.agents.config import load_adversaries_config, load_baselines_config

    calm = ScenarioConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "calm.yaml").read_text())
    )
    vol = ScenarioConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "volatile.yaml").read_text())
    )
    mom = ScenarioConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "momentum_ignition.yaml").read_text())
    )
    ood = ScenarioConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "ood_stress.yaml").read_text())
    )
    assert ood.base_volatility >= 3.0 * calm.base_volatility
    assert ood.informed_share >= 2.0 * vol.informed_share
    assert ood.momentum_ignition_rate >= 2.0 * mom.momentum_ignition_rate
    assert ood.sweeper_rate >= 2.0 * vol.sweeper_rate
    assert ood.tick_size != calm.tick_size
    assert ood.our_latency_us_median > calm.our_latency_us_median

    adv = load_adversaries_config()
    base = load_baselines_config()
    assert adv.probe.train_seed_start >= 0
    assert base.symmetric_mm.q_max == 50
