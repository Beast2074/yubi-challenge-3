"""Internal multi-maker league competing simultaneously on a shared Arena book."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
from typing import Any

import numpy as np

from aegis.agents.aegis_agent import AegisAgent
from aegis.agents.arena_sim import (
    NS_PER_MS,
    NS_PER_SECOND,
    _apply_actions,
    _build_flow_times,
    _mid_at_or_after,
    _seed_initial_book,
    _signed_markout,
)
from aegis.agents.base import BaseAgent, OracleView, PublicMarketView
from aegis.agents.config import load_adversaries_config
from aegis.agents.informed import InformedTrader, ToxicityCamouflage
from aegis.agents.latency_arb import LatencyArbitrageur
from aegis.agents.momentum_ignition import MomentumIgnition
from aegis.agents.noise import NoiseTrader
from aegis.agents.quote_stuffer import QuoteStuffer
from aegis.agents.rivals import discover_rival_classes
from aegis.agents.sweeper import Sweeper
from aegis.core.config import AegisConfig, ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.core.types import EventKind, Fill, MarketEvent, Order
from aegis.exchange.engine import Arena, LatencyModel
from aegis.world.fundamental import simulate_fundamental


@dataclass(frozen=True, slots=True)
class LeagueStanding:
    """Aggregated league standings for one competing market maker."""

    agent_name: str
    n_episodes: int
    mean_pnl: float
    median_pnl: float
    mean_fills: float
    mean_abs_inv: float
    mean_markout_1s: float
    win_rate: float

    def to_dict(self) -> dict[str, object]:
        """Serialize to JSON-ready plain dictionary."""
        return asdict(self)


def run_league_episode(
    cfg: AegisConfig,
    scenario: ScenarioConfig,
    *,
    seed: int,
    episode_seconds: int = 120,
    mm_step_ms: int = 100,
) -> dict[str, tuple[float, int, int, float]]:
    """Run AEGIS A5 against all discovered rival makers simultaneously on shared Arena."""
    horizon_ns = episode_seconds * NS_PER_SECOND
    streams = RngStreams(seed)
    fundamental = simulate_fundamental(
        scenario, streams.spawn("fundamental"), horizon_ns=horizon_ns, step_ms=10
    )
    arena = Arena(scenario, master_seed=seed, check_conservation=True)
    _seed_initial_book(arena, scenario)

    adv_cfg = load_adversaries_config()
    rival_cls = discover_rival_classes()

    makers: dict[str, BaseAgent] = {}
    ep_cfg = cfg.model_copy(update={"master_seed": seed, "scenario": scenario})
    aegis = AegisAgent("aegis_a5", streams.spawn("league:aegis_a5"), config=ep_cfg)
    makers["aegis_a5"] = aegis

    fills_by_maker: dict[str, list[Fill]] = {"aegis_a5": []}
    lo_lat, hi_lat = scenario.rival_latency_us_median_range
    mid_lat = 0.5 * (lo_lat + hi_lat)

    def _maker_cb(aid: str, ag: BaseAgent, ev: MarketEvent) -> None:
        if isinstance(ev.payload, Fill):
            fills_by_maker[aid].append(ev.payload)
            ag.on_fill(ev.payload)
        elif ev.kind == EventKind.REJECT and isinstance(ev.payload, Order):
            ag.on_reject(ev.payload)

    arena.register_agent(
        "aegis_a5",
        latency=LatencyModel(scenario.our_latency_us_median, scenario.our_latency_sigma),
        on_event=partial(_maker_cb, "aegis_a5", aegis),
    )
    arena.set_trade_listener(aegis.on_trade)

    for idx, (r_name, cls) in enumerate(sorted(rival_cls.items())):
        aid = f"rival_{r_name}"
        rng_r = streams.spawn(f"league:{aid}")
        r_agent = cls(aid, rng_r)
        makers[aid] = r_agent
        fills_by_maker[aid] = []
        lat_r = lo_lat if "Penny" in r_name or "Tight" in r_name else mid_lat + idx * 25.0
        arena.register_agent(
            aid,
            latency=LatencyModel(lat_r, 0.25),
            on_event=partial(_maker_cb, aid, r_agent),
        )

    all_agents: dict[str, tuple[BaseAgent, bool]] = {k: (v, False) for k, v in makers.items()}
    arena.register_agent("noise", latency=LatencyModel(250.0, 0.35))
    all_agents["noise"] = (NoiseTrader("noise", streams.spawn("noise"), adv_cfg.noise), False)

    if scenario.informed_share > 0.0:
        inf = InformedTrader(
            "informed",
            streams.spawn("informed"),
            adv_cfg.informed.model_copy(update={"lead_ms": scenario.informed_lead_ms}),
        )
        arena.register_agent("informed", latency=LatencyModel(120.0, 0.25))
        all_agents["informed"] = (inf, True)
    if scenario.camouflage_enabled:
        camo = ToxicityCamouflage("camouflage", streams.spawn("camouflage"), adv_cfg.camouflage)
        arena.register_agent("camouflage", latency=LatencyModel(150.0, 0.25))
        all_agents["camouflage"] = (camo, True)
    if scenario.momentum_ignition_rate > 0.0:
        mom = MomentumIgnition("mom_ign", streams.spawn("mom_ign"), adv_cfg.momentum_ignition)
        arena.register_agent("mom_ign", latency=LatencyModel(150.0, 0.25))
        all_agents["mom_ign"] = (mom, False)
    if scenario.quote_stuffer_rate > 0.0:
        stf = QuoteStuffer("stuffer", streams.spawn("stuffer"), adv_cfg.quote_stuffer)
        arena.register_agent("stuffer", latency=LatencyModel(80.0, 0.2))
        all_agents["stuffer"] = (stf, False)
    if scenario.sweeper_rate > 0.0:
        swp = Sweeper("sweeper", streams.spawn("sweeper"), adv_cfg.sweeper)
        arena.register_agent("sweeper", latency=LatencyModel(150.0, 0.2))
        all_agents["sweeper"] = (swp, True)
    if scenario.latency_arb_enabled:
        arb = LatencyArbitrageur("lat_arb", streams.spawn("lat_arb"), adv_cfg.latency_arb)
        arena.register_agent("lat_arb", latency=LatencyModel(arb.config.latency_us_median, 0.15))
        all_agents["lat_arb"] = (arb, True)

    last_mid = [scenario.initial_price]
    mid_times: list[int] = [0]
    mid_values: list[float] = [scenario.initial_price]

    def _invoke(aid: str, a_ref: Arena) -> None:
        ts_ns = a_ref.clock.now_ns()
        bb, ba = a_ref.book.best_bid(), a_ref.book.best_ask()
        cur_m = a_ref.book.mid_price()
        if cur_m is not None:
            last_mid[0] = cur_m
        if mid_times[-1] != ts_ns:
            mid_times.append(ts_ns)
            mid_values.append(last_mid[0])
        else:
            mid_values[-1] = last_mid[0]
        acc = a_ref.accounts[aid]
        view = PublicMarketView(
            ts_sim_ns=ts_ns,
            tick_size=scenario.tick_size,
            lot_size=scenario.lot_size,
            best_bid=bb.price if bb else None,
            best_ask=ba.price if ba else None,
            mid_price=cur_m,
            last_mid_price=last_mid[0],
            snapshot=a_ref.book.snapshot(ts_ns, seq=ts_ns, depth=3),
            inventory=acc.inventory,
            cash=acc.cash,
            resting_orders=a_ref.book.resting_orders(aid),
        )
        ag, needs_oracle = all_agents[aid]
        oracle: OracleView | None = None
        if needs_oracle:
            lead_ns = round(scenario.informed_lead_ms * NS_PER_MS)
            oracle = OracleView(
                fundamental_price=fundamental.value_at(ts_ns),
                lead_fundamental_price=fundamental.oracle_future_value(ts_ns, lead_ns),
                recent_jump_ticks=fundamental.recent_jump_ticks(ts_ns, 200 * NS_PER_MS),
            )
        _apply_actions(a_ref, aid, ag.on_step(ts_ns, view, oracle))

    step_ns = mm_step_ms * NS_PER_MS
    sched_ids = [aid for aid in all_agents if aid != "noise"]
    n_sched = max(1, len(sched_ids))
    for i, aid in enumerate(sched_ids):
        phase = (i * step_ns) // n_sched
        for ts in range(phase, horizon_ns, step_ns):
            arena.schedule_callback(ts, partial(_invoke, aid))

    flow_t = _build_flow_times(scenario, horizon_ns, streams.spawn("flow:arr"))
    flow_sel = streams.spawn("flow:sel")
    for ts_np in flow_t:
        u = float(flow_sel.uniform())
        aid = (
            "informed"
            if ("informed" in all_agents and u < scenario.informed_share)
            else (
                "camouflage"
                if ("camouflage" in all_agents and u < scenario.informed_share + 0.25)
                else "noise"
            )
        )
        arena.schedule_callback(int(ts_np), partial(_invoke, aid))

    res = arena.run(until_ns=horizon_ns)
    final_mid = arena.book.mid_price() or last_mid[0]
    out: dict[str, tuple[float, int, int, float]] = {}
    for m_name in makers:
        acc = res.accounts[m_name]
        pnl = acc.cash + acc.inventory * final_mid
        fls = fills_by_maker[m_name]
        mos = [
            _signed_markout(f, _mid_at_or_after(mid_times, mid_values, f.ts_sim_ns + NS_PER_SECOND))
            for f in fls
        ]
        mean_mo = sum(mos) / len(mos) if mos else 0.0
        out[m_name] = (pnl, len(fls), acc.inventory, mean_mo)
    return out


def _league_worker(
    task: tuple[dict[str, Any], dict[str, Any], int, int],
) -> dict[str, tuple[float, int, int, float]]:
    cfg_d, sc_d, seed, ep_s = task
    return run_league_episode(
        AegisConfig.model_validate(cfg_d),
        ScenarioConfig.model_validate(sc_d),
        seed=seed,
        episode_seconds=ep_s,
    )


def run_league_suite(
    cfg: AegisConfig,
    scenarios: list[ScenarioConfig],
    seeds: list[int],
    *,
    episode_seconds: int = 120,
) -> list[LeagueStanding]:
    """Execute multi-maker league across scenarios/seeds and rank competitors."""
    cfg_d = cfg.model_dump(mode="python")
    tasks = [
        (cfg_d, sc.model_dump(mode="python"), s, episode_seconds) for sc in scenarios for s in seeds
    ]
    raw_results = [_league_worker(t) for t in tasks]

    agent_names = sorted(raw_results[0].keys())
    wins: dict[str, int] = {k: 0 for k in agent_names}
    per_agent: dict[str, list[tuple[float, int, int, float]]] = {k: [] for k in agent_names}
    for ep_res in raw_results:
        best_agent = max(ep_res, key=lambda name: ep_res[name][0])
        wins[best_agent] += 1
        for k, vals in ep_res.items():
            per_agent[k].append(vals)

    n_ep = len(raw_results)
    standings: list[LeagueStanding] = []
    for k in agent_names:
        rows = per_agent[k]
        pnls = [r[0] for r in rows]
        fills = [r[1] for r in rows]
        invs = [abs(r[2]) for r in rows]
        mos = [r[3] for r in rows]
        standings.append(
            LeagueStanding(
                agent_name=k,
                n_episodes=n_ep,
                mean_pnl=round(float(np.mean(pnls)), 3),
                median_pnl=round(float(np.median(pnls)), 3),
                mean_fills=round(float(np.mean(fills)), 1),
                mean_abs_inv=round(float(np.mean(invs)), 2),
                mean_markout_1s=round(float(np.mean(mos)), 5),
                win_rate=round(wins[k] / max(1, n_ep), 4),
            )
        )
    standings.sort(key=lambda s: s.mean_pnl, reverse=True)
    return standings
