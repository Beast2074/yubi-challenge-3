"""Multi-agent roster registration and episode risk/rate statistics helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from aegis.agents.base import BaseAgent
from aegis.agents.baselines import FixedASMM, PennyJumper
from aegis.agents.config import load_adversaries_config, load_baselines_config
from aegis.agents.informed import InformedTrader, ToxicityCamouflage
from aegis.agents.latency_arb import LatencyArbitrageur
from aegis.agents.momentum_ignition import MomentumIgnition
from aegis.agents.noise import NoiseTrader
from aegis.agents.quote_stuffer import QuoteStuffer
from aegis.agents.sweeper import Sweeper
from aegis.core.config import ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.core.types import EventKind, Fill, MarketEvent, Order
from aegis.exchange.engine import Arena, LatencyModel


@dataclass(frozen=True, slots=True)
class AdversaryMix:
    """Overrides selecting which adversarial/rival classes are active in an episode."""

    enable_informed: bool = True
    enable_momentum_ignition: bool = True
    enable_quote_stuffer: bool = True
    enable_sweeper: bool = True
    enable_latency_arb: bool = True
    enable_camouflage: bool = True
    enable_rivals: bool = True


def compute_episode_perf_stats(
    equities: Sequence[float],
    *,
    step_ms: int,
    fill_count: int,
    episode_seconds: int,
    quoted_steps: int,
    total_steps: int,
) -> tuple[float, float, float, float, float]:
    """Return `(mtm_sharpe, mtm_sortino, step_cvar_5, fill_rate_per_min, quote_uptime_pct)`."""
    eq_arr = np.asarray(equities, dtype=np.float64)
    if eq_arr.shape[0] >= 3:
        d_eq = np.diff(eq_arr)
        mean_d = float(np.mean(d_eq))
        sd_eq = float(np.std(d_eq))
        down_eq = np.minimum(0.0, d_eq)
        down_sd = float(np.sqrt(np.mean(down_eq * down_eq)))
        ann = float(np.sqrt(max(1.0, (252.0 * 23_400.0) / (step_ms / 1000.0))))
        mtm_sharpe = (mean_d / sd_eq) * ann if sd_eq > 1e-12 else 0.0
        mtm_sortino = (mean_d / down_sd) * ann if down_sd > 1e-12 else 0.0
        k5 = max(1, d_eq.shape[0] // 20)
        step_cvar_5 = float(np.mean(np.sort(d_eq)[:k5]))
    else:
        mtm_sharpe = 0.0
        mtm_sortino = 0.0
        step_cvar_5 = 0.0
    fill_rate_per_min = float(fill_count) / max(1e-6, float(episode_seconds) / 60.0)
    quote_uptime_pct = 100.0 * float(quoted_steps) / float(max(1, total_steps))
    return mtm_sharpe, mtm_sortino, step_cvar_5, fill_rate_per_min, quote_uptime_pct


def subject_q_max(subject_agent: BaseAgent, override: int | None = None) -> int:
    """Resolve hard `q_max` bound for subject market maker."""
    if override is not None:
        return override
    risk_cfg = getattr(subject_agent, "risk_config", None)
    if risk_cfg is not None and hasattr(risk_cfg, "q_max"):
        return int(risk_cfg.q_max)
    pol = getattr(subject_agent, "policy", None)
    if pol is not None and hasattr(pol, "config"):
        return int(pol.config.q_max)
    cfg_obj = getattr(subject_agent, "config", None)
    if cfg_obj is not None and hasattr(cfg_obj, "q_max"):
        return int(cfg_obj.q_max)
    return 50


def register_world_agents(
    arena: Arena,
    scenario: ScenarioConfig,
    streams: RngStreams,
    mix: AdversaryMix,
    subject_agent: BaseAgent,
    subject_fills: list[Fill],
    subject_max_position: int | None = None,
) -> dict[str, tuple[BaseAgent, bool]]:
    """Instantiate and register subject, noise, enabled adversaries, and rival MMs."""
    adv_cfg = load_adversaries_config()
    base_cfg = load_baselines_config()
    q_cap = subject_q_max(subject_agent, subject_max_position)

    def _on_subject_event(ev: MarketEvent) -> None:
        if isinstance(ev.payload, Fill):
            subject_fills.append(ev.payload)
            subject_agent.on_fill(ev.payload)
        elif ev.kind == EventKind.REJECT and isinstance(ev.payload, Order):
            subject_agent.on_reject(ev.payload)

    arena.register_agent(
        subject_agent.agent_id,
        latency=LatencyModel(scenario.our_latency_us_median, scenario.our_latency_sigma),
        on_event=_on_subject_event,
        max_position=q_cap,
    )
    arena.set_trade_listener(subject_agent.on_trade)
    agents: dict[str, tuple[BaseAgent, bool]] = {subject_agent.agent_id: (subject_agent, False)}
    arena.register_agent(
        "noise", latency=LatencyModel(250.0, 0.35), max_position=adv_cfg.noise.max_inventory
    )
    agents["noise"] = (NoiseTrader("noise", streams.spawn("agent:noise"), adv_cfg.noise), False)

    if mix.enable_informed and scenario.informed_share > 0.0:
        inf_cfg = adv_cfg.informed.model_copy(update={"lead_ms": scenario.informed_lead_ms})
        inf = InformedTrader("informed", streams.spawn("agent:informed"), inf_cfg)
        arena.register_agent(
            "informed", latency=LatencyModel(120.0, 0.25), max_position=inf_cfg.max_inventory
        )
        agents["informed"] = (inf, True)

    if mix.enable_camouflage and scenario.camouflage_enabled:
        camo = ToxicityCamouflage(
            "camouflage", streams.spawn("agent:camouflage"), adv_cfg.camouflage
        )
        arena.register_agent(
            "camouflage",
            latency=LatencyModel(150.0, 0.25),
            max_position=adv_cfg.camouflage.max_inventory,
        )
        agents["camouflage"] = (camo, True)

    if mix.enable_momentum_ignition and scenario.momentum_ignition_rate > 0.0:
        mom_cfg = adv_cfg.momentum_ignition.model_copy(
            update={"ignition_prob_per_step": min(1.0, scenario.momentum_ignition_rate)}
        )
        mom = MomentumIgnition("mom_ign", streams.spawn("agent:mom_ign"), mom_cfg)
        arena.register_agent(
            "mom_ign", latency=LatencyModel(150.0, 0.25), max_position=mom_cfg.max_inventory
        )
        agents["mom_ign"] = (mom, False)

    if mix.enable_quote_stuffer and scenario.quote_stuffer_rate > 0.0:
        stuffer = QuoteStuffer("stuffer", streams.spawn("agent:stuffer"), adv_cfg.quote_stuffer)
        arena.register_agent(
            "stuffer",
            latency=LatencyModel(80.0, 0.2),
            max_position=adv_cfg.quote_stuffer.max_inventory,
        )
        agents["stuffer"] = (stuffer, False)

    if mix.enable_sweeper and scenario.sweeper_rate > 0.0:
        swp_cfg = adv_cfg.sweeper.model_copy(update={"sweep_prob": min(1.0, scenario.sweeper_rate)})
        sweeper = Sweeper("sweeper", streams.spawn("agent:sweeper"), swp_cfg)
        arena.register_agent(
            "sweeper", latency=LatencyModel(150.0, 0.2), max_position=swp_cfg.max_inventory
        )
        agents["sweeper"] = (sweeper, True)

    if mix.enable_latency_arb and scenario.latency_arb_enabled:
        lat_arb = LatencyArbitrageur("lat_arb", streams.spawn("agent:lat_arb"), adv_cfg.latency_arb)
        arena.register_agent(
            "lat_arb",
            latency=LatencyModel(lat_arb.config.latency_us_median, 0.15),
            max_position=lat_arb.config.max_inventory,
        )
        agents["lat_arb"] = (lat_arb, True)

    if mix.enable_rivals and scenario.rival_mm_count > 0:
        lo, hi = scenario.rival_latency_us_median_range
        rival_lat = 0.5 * (lo + hi)
        if scenario.rival_mm_count >= 1:
            arena.register_agent(
                "rival_as",
                latency=LatencyModel(rival_lat, 0.3),
                max_position=base_cfg.fixed_as_mm.q_max,
            )
            agents["rival_as"] = (
                FixedASMM("rival_as", streams.spawn("agent:rival_as"), base_cfg.fixed_as_mm),
                False,
            )
        if scenario.rival_mm_count >= 2:
            arena.register_agent(
                "rival_pj",
                latency=LatencyModel(lo, 0.25),
                max_position=base_cfg.penny_jumper.q_max,
            )
            agents["rival_pj"] = (
                PennyJumper("rival_pj", streams.spawn("agent:rival_pj"), base_cfg.penny_jumper),
                False,
            )

    return agents
