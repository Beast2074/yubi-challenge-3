"""Paired adversarial tests (WITH vs WITHOUT) on train seeds 0-999 only.

Every adversary parameter and probe threshold is loaded from validated YAML
(`configs/agents/adversaries.yaml`, `configs/eval.yaml`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import yaml

from aegis.agents.arena_sim import (
    _apply_actions,
    _mid_at_or_after,
    _seed_initial_book,
    _signed_markout,
)
from aegis.agents.base import BaseAgent, OracleView, PublicMarketView
from aegis.agents.baselines import SymmetricMM, SymmetricMMConfig
from aegis.agents.config import AdversariesRosterConfig, load_adversaries_config
from aegis.agents.informed import InformedTrader, ToxicityCamouflage
from aegis.agents.latency_arb import LatencyArbitrageur
from aegis.agents.momentum_ignition import MomentumIgnition
from aegis.agents.noise import NoiseTrader, NoiseTraderConfig
from aegis.agents.quote_stuffer import QuoteStuffer
from aegis.agents.sweeper import Sweeper
from aegis.core.config import EvalConfig, ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.core.types import Fill
from aegis.exchange.engine import Arena, LatencyModel
from aegis.world.flow import generate_poisson_arrivals_ns
from aegis.world.fundamental import simulate_fundamental

REPO_ROOT = Path(__file__).resolve().parents[2]
NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000


@dataclass(frozen=True, slots=True)
class ProbeMetrics:
    """Subject markout summary from one paired simulation run."""

    mean_mid_markout_1s: float
    mean_fv_markout_1s: float
    fill_count: int


def _bootstrap_ci_95(
    samples: list[float], *, n_resamples: int, seed: int = 999
) -> tuple[float, float, float]:
    arr = np.asarray(samples, dtype=np.float64)
    rng = np.random.default_rng(np.random.PCG64(np.random.SeedSequence(seed)))
    idx = rng.integers(0, arr.shape[0], size=(n_resamples, arr.shape[0]))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi)


def _run_paired_episode(
    *,
    seed: int,
    scenario: ScenarioConfig,
    roster: AdversariesRosterConfig,
    adv_builder: Callable[
        [np.random.Generator, AdversariesRosterConfig], tuple[BaseAgent, bool, float]
    ]
    | None,
) -> ProbeMetrics:
    """Run one episode with identical fundamental, noise, and MM streams."""
    p = roster.probe
    horizon_ns = p.episode_seconds * NS_PER_SECOND
    streams = RngStreams(seed)
    fundamental = simulate_fundamental(
        scenario, streams.spawn("fundamental"), horizon_ns=horizon_ns, step_ms=10
    )
    arena = Arena(scenario, master_seed=seed, check_conservation=True)
    _seed_initial_book(arena, scenario)

    mm_fills: list[Fill] = []
    mm = SymmetricMM(
        "mm",
        streams.spawn("mm"),
        SymmetricMMConfig(
            half_spread_ticks=p.mm_half_spread_ticks,
            quote_lots=p.mm_quote_lots,
            q_max=p.mm_q_max,
        ),
    )
    arena.register_agent(
        "mm",
        latency=LatencyModel(scenario.our_latency_us_median, 0.0),
        on_event=lambda ev: mm_fills.append(ev.payload) if isinstance(ev.payload, Fill) else None,
    )

    noise_cfg = NoiseTraderConfig(
        passive_prob=p.probe_noise_passive_prob,
        max_lots=p.probe_noise_max_lots,
        min_depth_ticks=p.probe_noise_min_depth_ticks,
        max_depth_ticks=p.probe_noise_max_depth_ticks,
        cancel_stale_after_ns=p.probe_noise_cancel_ns,
        max_resting_orders=p.probe_noise_max_resting,
    )
    noise = NoiseTrader("noise_lp", streams.spawn("noise"), noise_cfg)
    arena.register_agent("noise_lp", latency=LatencyModel(200.0, 0.0))

    agents: dict[str, tuple[BaseAgent, bool]] = {"mm": (mm, False), "noise_lp": (noise, False)}
    adv_id: str | None = None
    if adv_builder is not None:
        adv, needs_oracle, adv_lat = adv_builder(streams.spawn("adversary"), roster)
        arena.register_agent(adv.agent_id, latency=LatencyModel(adv_lat, 0.0))
        agents[adv.agent_id] = (adv, needs_oracle)
        adv_id = adv.agent_id

    last_mid_box = [scenario.initial_price]
    mid_times: list[int] = [0]
    mid_values: list[float] = [scenario.initial_price]

    def _invoke(aid: str, a_ref: Arena) -> None:
        ts_ns = a_ref.clock.now_ns()
        best_b, best_a = a_ref.book.best_bid(), a_ref.book.best_ask()
        cur_mid = a_ref.book.mid_price()
        if cur_mid is not None:
            last_mid_box[0] = cur_mid
        if mid_times[-1] != ts_ns:
            mid_times.append(ts_ns)
            mid_values.append(last_mid_box[0])
        else:
            mid_values[-1] = last_mid_box[0]
        acc = a_ref.accounts[aid]
        view = PublicMarketView(
            ts_sim_ns=ts_ns,
            tick_size=scenario.tick_size,
            lot_size=scenario.lot_size,
            best_bid=best_b.price if best_b else None,
            best_ask=best_a.price if best_a else None,
            mid_price=cur_mid,
            last_mid_price=last_mid_box[0],
            snapshot=a_ref.book.snapshot(ts_ns, seq=ts_ns, depth=3),
            inventory=acc.inventory,
            cash=acc.cash,
            resting_orders=a_ref.book.resting_orders(aid),
        )
        obj, use_oracle = agents[aid]
        oracle = (
            OracleView(
                fundamental_price=fundamental.value_at(ts_ns),
                lead_fundamental_price=fundamental.oracle_future_value(
                    ts_ns, round(roster.informed.lead_ms * NS_PER_MS)
                ),
                recent_jump_ticks=fundamental.recent_jump_ticks(ts_ns, 200 * NS_PER_MS),
            )
            if use_oracle
            else None
        )
        _apply_actions(a_ref, aid, obj.on_step(ts_ns, view, oracle))

    for ts_ns in range(0, horizon_ns, 100 * NS_PER_MS):
        arena.schedule_callback(ts_ns, partial(_invoke, "mm"))
        if adv_id is not None and ts_ns + 50 * NS_PER_MS < horizon_ns:
            arena.schedule_callback(ts_ns + 50 * NS_PER_MS, partial(_invoke, adv_id))

    noise_times = generate_poisson_arrivals_ns(
        p.noise_arrival_rate, horizon_ns, streams.spawn("flow:noise")
    )
    for t_np in noise_times:
        arena.schedule_callback(int(t_np), partial(_invoke, "noise_lp"))

    arena.run(until_ns=horizon_ns)
    if not mm_fills:
        return ProbeMetrics(mean_mid_markout_1s=0.0, mean_fv_markout_1s=0.0, fill_count=0)

    mid_mos = [
        _signed_markout(f, _mid_at_or_after(mid_times, mid_values, f.ts_sim_ns + NS_PER_SECOND))
        for f in mm_fills
    ]
    fv_mos = [
        _signed_markout(f, fundamental.value_at(f.ts_sim_ns + NS_PER_SECOND)) for f in mm_fills
    ]
    n = len(mm_fills)
    return ProbeMetrics(
        mean_mid_markout_1s=float(sum(mid_mos) / n),
        mean_fv_markout_1s=float(sum(fv_mos) / n),
        fill_count=n,
    )


def _probe_scenario(roster: AdversariesRosterConfig, vol_mode: str) -> ScenarioConfig:
    p = roster.probe
    if vol_mode == "calm":
        bvol, jint = p.base_volatility_calm, p.jump_intensity_calm
    elif vol_mode == "arb":
        bvol, jint = p.base_volatility_arb, p.jump_intensity_arb
    else:
        bvol, jint = p.base_volatility_default, p.jump_intensity_default
    return ScenarioConfig(
        name=f"adv_probe_{vol_mode}",
        tick_size=0.01,
        lot_size=1,
        initial_price=100.0,
        episode_seconds=p.episode_seconds,
        our_latency_us_median=300.0,
        our_latency_sigma=0.0,
        rival_latency_us_median_range=(200.0, 400.0),
        maker_rebate_per_share=0.001,
        taker_fee_per_share=0.002,
        starting_capital=100_000.0,
        base_volatility=bvol,
        jump_intensity=jint,
        noise_arrival_rate=p.noise_arrival_rate,
        informed_share=0.2,
    )


@pytest.mark.parametrize(
    ("name", "vol_mode", "check_fv", "adv_factory"),
    [
        (
            "InformedTrader",
            "default",
            False,
            lambda r, cfg: (InformedTrader("inf", r, cfg.informed), True, 100.0),
        ),
        (
            "MomentumIgnition",
            "calm",
            False,
            lambda r, cfg: (MomentumIgnition("mom", r, cfg.momentum_ignition), False, 120.0),
        ),
        (
            "QuoteStuffer",
            "calm",
            True,
            lambda r, cfg: (QuoteStuffer("stf", r, cfg.quote_stuffer), False, 80.0),
        ),
        (
            "Sweeper",
            "default",
            False,
            lambda r, cfg: (Sweeper("swp", r, cfg.sweeper), True, 120.0),
        ),
        (
            "LatencyArbitrageur",
            "arb",
            False,
            lambda r, cfg: (
                LatencyArbitrageur("arb", r, cfg.latency_arb),
                True,
                cfg.latency_arb.latency_us_median,
            ),
        ),
        (
            "ToxicityCamouflage",
            "default",
            True,
            lambda r, cfg: (ToxicityCamouflage("camo", r, cfg.camouflage), True, 100.0),
        ),
    ],
)
def test_paired_adversary_degrades_markout_with_ci_excluding_zero(
    name: str,
    vol_mode: str,
    check_fv: bool,
    adv_factory: Callable[
        [np.random.Generator, AdversariesRosterConfig], tuple[BaseAgent, bool, float]
    ],
) -> None:
    """Paired WITH vs WITHOUT runs on train seeds must show strictly negative markout delta."""
    eval_raw = yaml.safe_load((REPO_ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))
    eval_cfg = EvalConfig.model_validate(eval_raw)
    roster = load_adversaries_config()
    p = roster.probe
    seeds = [p.train_seed_start + i for i in range(p.train_seed_count)]
    assert all(eval_cfg.seeds_train.contains(s) for s in seeds)

    scenario = _probe_scenario(roster, vol_mode)
    mid_deltas: list[float] = []
    fv_deltas: list[float] = []
    min_fills = 10**9

    for seed in seeds:
        base = _run_paired_episode(seed=seed, scenario=scenario, roster=roster, adv_builder=None)
        with_adv = _run_paired_episode(
            seed=seed, scenario=scenario, roster=roster, adv_builder=adv_factory
        )
        min_fills = min(min_fills, base.fill_count, with_adv.fill_count)
        mid_deltas.append(with_adv.mean_mid_markout_1s - base.mean_mid_markout_1s)
        fv_deltas.append(with_adv.mean_fv_markout_1s - base.mean_fv_markout_1s)

    assert min_fills > 0
    m_mean, m_lo, m_hi = _bootstrap_ci_95(mid_deltas, n_resamples=p.bootstrap_resamples)
    assert m_mean < 0.0 and m_hi < 0.0, (
        f"{name} paired mid markout delta failed: mean={m_mean:.5f}, CI=[{m_lo:.5f}, {m_hi:.5f}]"
    )

    if check_fv:
        f_mean, f_lo, f_hi = _bootstrap_ci_95(fv_deltas, n_resamples=p.bootstrap_resamples)
        assert f_mean < 0.0 and f_hi < 0.0, (
            f"{name} paired fundamental markout delta failed: "
            f"mean={f_mean:.5f}, 95% CI=[{f_lo:.5f}, {f_hi:.5f}]"
        )
