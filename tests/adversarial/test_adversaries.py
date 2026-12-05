"""Adversarial tests proving each adversary hurts SymmetricMM with CI excluding zero."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from aegis.agents.arena_sim import (
    _apply_actions,
    _mid_at_or_after,
    _seed_initial_book,
    _signed_markout,
)
from aegis.agents.base import BaseAgent, OracleView, PublicMarketView
from aegis.agents.baselines import SymmetricMM, SymmetricMMConfig
from aegis.agents.informed import (
    InformedTrader,
    InformedTraderConfig,
    ToxicityCamouflage,
    ToxicityCamouflageConfig,
)
from aegis.agents.latency_arb import LatencyArbConfig, LatencyArbitrageur
from aegis.agents.momentum_ignition import MomentumIgnition, MomentumIgnitionConfig
from aegis.agents.noise import NoiseTrader, NoiseTraderConfig
from aegis.agents.quote_stuffer import QuoteStuffer, QuoteStufferConfig
from aegis.agents.sweeper import Sweeper, SweeperConfig
from aegis.core.config import ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.core.types import Fill
from aegis.exchange.engine import Arena, LatencyModel
from aegis.world.fundamental import simulate_fundamental

NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000


def _bootstrap_ci_95(samples: list[float], seed: int = 999) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via 2,000 deterministic bootstrap resamples."""
    arr = np.asarray(samples, dtype=np.float64)
    rng = np.random.default_rng(np.random.PCG64(np.random.SeedSequence(seed)))
    idx = rng.integers(0, arr.shape[0], size=(2_000, arr.shape[0]))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(arr)), float(lo), float(hi)


def _run_adversary_probe(
    *,
    seed: int,
    scenario: ScenarioConfig,
    adv_builder: Callable[[np.random.Generator], tuple[BaseAgent, bool, float]],
    mm_half_spread_ticks: int = 1,
    episode_seconds: int = 40,
) -> tuple[float, int]:
    """Run SymmetricMM + passive LP against one adversary; return (mean_markout_1s, fills)."""
    horizon_ns = episode_seconds * NS_PER_SECOND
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
        SymmetricMMConfig(half_spread_ticks=mm_half_spread_ticks, quote_lots=3, q_max=100),
    )
    arena.register_agent(
        "mm",
        latency=LatencyModel(scenario.our_latency_us_median, 0.0),
        on_event=lambda ev: mm_fills.append(ev.payload) if isinstance(ev.payload, Fill) else None,
    )
    # Outer passive liquidity backstop avoids pinning touch while keeping book two-sided
    passive_lp = NoiseTrader(
        "passive_lp",
        streams.spawn("passive_lp"),
        NoiseTraderConfig(
            passive_prob=1.0,
            max_lots=2,
            min_depth_ticks=4,
            max_depth_ticks=8,
            cancel_stale_after_ns=500_000_000,
            max_resting_orders=8,
        ),
    )
    arena.register_agent("passive_lp", latency=LatencyModel(200.0, 0.0))

    adv, needs_oracle, adv_lat_us = adv_builder(streams.spawn("adversary"))
    arena.register_agent(adv.agent_id, latency=LatencyModel(adv_lat_us, 0.0))

    agents: dict[str, tuple[BaseAgent, bool]] = {
        "mm": (mm, False),
        "passive_lp": (passive_lp, False),
        adv.agent_id: (adv, needs_oracle),
    }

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
                lead_fundamental_price=fundamental.oracle_future_value(ts_ns, 80 * NS_PER_MS),
                recent_jump_ticks=fundamental.recent_jump_ticks(ts_ns, 200 * NS_PER_MS),
            )
            if use_oracle
            else None
        )
        _apply_actions(a_ref, aid, obj.on_step(ts_ns, view, oracle))

    for ts_ns in range(0, horizon_ns, 100 * NS_PER_MS):
        arena.schedule_callback(ts_ns, lambda a_ref: _invoke("mm", a_ref))
        if ts_ns + 25 * NS_PER_MS < horizon_ns:
            arena.schedule_callback(
                ts_ns + 25 * NS_PER_MS, lambda a_ref: _invoke("passive_lp", a_ref)
            )
        if ts_ns + 50 * NS_PER_MS < horizon_ns:
            arena.schedule_callback(
                ts_ns + 50 * NS_PER_MS, lambda a_ref, _id=adv.agent_id: _invoke(_id, a_ref)
            )

    arena.run(until_ns=horizon_ns)
    if not mm_fills:
        return 0.0, 0
    markouts = [
        _signed_markout(f, _mid_at_or_after(mid_times, mid_values, f.ts_sim_ns + NS_PER_SECOND))
        for f in mm_fills
    ]
    return float(sum(markouts) / len(markouts)), len(mm_fills)


def _base_scenario(*, base_vol: float = 0.03, jump_intensity: float = 0.20) -> ScenarioConfig:
    return ScenarioConfig(
        name="adv_probe",
        tick_size=0.01,
        lot_size=1,
        initial_price=100.0,
        episode_seconds=40,
        our_latency_us_median=300.0,
        our_latency_sigma=0.0,
        rival_latency_us_median_range=(200.0, 400.0),
        maker_rebate_per_share=0.001,
        taker_fee_per_share=0.002,
        starting_capital=100_000.0,
        base_volatility=base_vol,
        jump_intensity=jump_intensity,
        noise_arrival_rate=10.0,
        informed_share=0.2,
    )


@pytest.mark.parametrize(
    ("name", "adv_factory", "scen_kwargs", "mm_hs"),
    [
        (
            "InformedTrader",
            lambda r: (
                InformedTrader(
                    "inf", r, InformedTraderConfig(lead_ms=80.0, edge_ticks=1.5, max_lots=6)
                ),
                True,
                100.0,
            ),
            {"base_vol": 0.03, "jump_intensity": 0.25},
            1,
        ),
        (
            "MomentumIgnition",
            lambda r: (
                MomentumIgnition(
                    "mom",
                    r,
                    MomentumIgnitionConfig(
                        ignition_prob_per_step=0.25,
                        burst_orders=4,
                        burst_lots=5,
                        walk_ticks=6,
                        hold_steps=12,
                    ),
                ),
                False,
                120.0,
            ),
            {"base_vol": 0.015, "jump_intensity": 0.05},
            1,
        ),
        (
            "QuoteStuffer",
            lambda r: (
                QuoteStuffer(
                    "stf", r, QuoteStufferConfig(layers=2, layer_lots=15, hit_lots=4, lift_cycles=2)
                ),
                False,
                80.0,
            ),
            {"base_vol": 0.015, "jump_intensity": 0.05},
            1,
        ),
        (
            "Sweeper",
            lambda r: (
                Sweeper(
                    "swp", r, SweeperConfig(sweep_prob=0.50, min_lots=6, max_lots=12, walk_ticks=6)
                ),
                True,
                120.0,
            ),
            {"base_vol": 0.03, "jump_intensity": 0.25},
            1,
        ),
        (
            "LatencyArbitrageur",
            lambda r: (
                LatencyArbitrageur(
                    "arb",
                    r,
                    LatencyArbConfig(
                        latency_us_median=35.0,
                        jump_threshold_ticks=1.0,
                        edge_ticks=1.5,
                        snipe_lots=6,
                    ),
                ),
                True,
                35.0,
            ),
            {"base_vol": 0.035, "jump_intensity": 0.35},
            1,
        ),
        (
            "ToxicityCamouflage",
            lambda r: (
                ToxicityCamouflage(
                    "camo",
                    r,
                    ToxicityCamouflageConfig(
                        benign_window_s=6.0, toxic_window_s=14.0, edge_ticks=1.5, max_lots=6
                    ),
                ),
                True,
                100.0,
            ),
            {"base_vol": 0.03, "jump_intensity": 0.25},
            1,
        ),
    ],
)
def test_each_adversary_causes_negative_markout_with_ci_excluding_zero(
    name: str,
    adv_factory: Callable[[np.random.Generator], tuple[BaseAgent, bool, float]],
    scen_kwargs: dict[str, float],
    mm_hs: int,
) -> None:
    """Each adversary must impose strictly negative 1s markout on SymmetricMM (95% CI < 0)."""
    scenario = _base_scenario(**scen_kwargs)
    seeds = list(range(100, 114))
    markouts: list[float] = []
    total_fills = 0

    for seed in seeds:
        mo, fills = _run_adversary_probe(
            seed=seed,
            scenario=scenario,
            adv_builder=adv_factory,
            mm_half_spread_ticks=mm_hs,
            episode_seconds=40,
        )
        markouts.append(mo)
        total_fills += fills

    mean_mo, ci_lo, ci_hi = _bootstrap_ci_95(markouts, seed=42)
    assert total_fills >= 14, f"{name}: too few fills ({total_fills}) to measure markout"
    assert mean_mo < 0.0 and ci_hi < 0.0, (
        f"{name} negative markout failed: mean={mean_mo:.5f}, CI=[{ci_lo:.5f}, {ci_hi:.5f}]"
    )
