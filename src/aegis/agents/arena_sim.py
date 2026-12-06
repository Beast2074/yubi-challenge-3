"""Multi-agent discrete-event simulation runner for world/adversary evaluation (P2)."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from functools import partial

import numpy as np

from aegis.agents.base import (
    AgentAction,
    BaseAgent,
    CancelAction,
    OracleView,
    PublicMarketView,
    ReplaceAction,
    SubmitAction,
)
from aegis.agents.roster import (
    AdversaryMix,
    compute_episode_perf_stats,
    register_world_agents,
)
from aegis.core.config import ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.core.types import Fill, Order, OrderType, Side
from aegis.exchange.engine import Arena, LatencyModel
from aegis.exchange.journal import ExchangeAccount
from aegis.world.flow import HawkesProcess, generate_poisson_arrivals_ns
from aegis.world.fundamental import FundamentalPath, simulate_fundamental

NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000
_register_world_agents = register_world_agents


@dataclass(frozen=True, slots=True)
class EpisodeFillRecord:
    """Subject fill paired with future mid markouts."""

    fill: Fill
    markout_200ms: float
    markout_1s: float
    markout_5s: float


@dataclass(frozen=True, slots=True)
class WorldEpisodeResult:
    """Summary metrics from running one multi-agent world episode."""

    subject_id: str
    pnl: float
    final_inventory: int
    final_cash: float
    final_mid: float
    fill_count: int
    mean_markout_200ms: float
    mean_markout_1s: float
    mean_markout_5s: float
    journal_hash: str
    state_hash: str
    fill_records: tuple[EpisodeFillRecord, ...]
    accounts: dict[str, ExchangeAccount]
    max_drawdown_pct: float = 0.0
    max_abs_inventory: int = 0
    mtm_sharpe: float = 0.0
    cancels_sent: int = 0
    mtm_sortino: float = 0.0
    step_cvar_5: float = 0.0
    fill_rate_per_min: float = 0.0
    quote_uptime_pct: float = 100.0


def _seed_initial_book(arena: Arena, scenario: ScenarioConfig) -> None:
    """Seed temporary passive liquidity at t=0 and cancel unexecuted seed orders at t=500ms."""
    arena.register_agent("seed_liq_b", latency=LatencyModel(1.0, 0.0), max_position=100)
    arena.register_agent("seed_liq_a", latency=LatencyModel(1.0, 0.0), max_position=100)
    tick = scenario.tick_size
    p0 = scenario.initial_price
    seed_ids: list[tuple[str, str]] = []
    for lvl in range(1, 5):
        bid_id = f"init-b-{lvl}"
        ask_id = f"init-a-{lvl}"
        seed_ids.append(("seed_liq_b", bid_id))
        seed_ids.append(("seed_liq_a", ask_id))
        arena.schedule_submit(
            Order(
                client_order_id=bid_id,
                agent_id="seed_liq_b",
                side=Side.BUY,
                price=round(p0 - lvl * tick, 10),
                qty=4 * scenario.lot_size,
                order_type=OrderType.LIMIT,
                ts_sim_ns=0,
            ),
            apply_latency=False,
        )
        arena.schedule_submit(
            Order(
                client_order_id=ask_id,
                agent_id="seed_liq_a",
                side=Side.SELL,
                price=round(p0 + lvl * tick, 10),
                qty=4 * scenario.lot_size,
                order_type=OrderType.LIMIT,
                ts_sim_ns=0,
            ),
            apply_latency=False,
        )

    def _clear_seed_orders(a_ref: Arena) -> None:
        now_ns = a_ref.clock.now_ns()
        for aid, oid in seed_ids:
            a_ref.schedule_cancel(aid, oid, now_ns, apply_latency=False)

    arena.schedule_callback(500 * NS_PER_MS, _clear_seed_orders)


def _apply_actions(arena: Arena, agent_id: str, actions: list[AgentAction]) -> None:
    for act in actions:
        if isinstance(act, SubmitAction):
            arena.schedule_submit(act.order)
        elif isinstance(act, CancelAction):
            arena.schedule_cancel(agent_id, act.order_id, arena.clock.now_ns())
        elif isinstance(act, ReplaceAction):
            arena.schedule_replace(act.old_order_id, act.new_order)


def _mid_at_or_after(mid_times: list[int], mid_values: list[float], target_ns: int) -> float:
    idx = bisect.bisect_left(mid_times, target_ns)
    return mid_values[-1] if idx >= len(mid_values) else mid_values[idx]


def _signed_markout(fill: Fill, future_mid: float) -> float:
    return (future_mid - fill.price) if fill.side == Side.BUY else (fill.price - future_mid)


def _build_flow_times(
    scenario: ScenarioConfig, horizon_ns: int, rng: np.random.Generator
) -> np.ndarray:
    if scenario.use_hawkes_flow:
        br = scenario.hawkes_alpha / scenario.hawkes_beta
        mu = max(0.1, scenario.noise_arrival_rate * (1.0 - br))
        return HawkesProcess(
            mu=mu, alpha=scenario.hawkes_alpha, beta=scenario.hawkes_beta
        ).simulate_ns(horizon_ns, rng)
    return generate_poisson_arrivals_ns(scenario.noise_arrival_rate, horizon_ns, rng)


def run_world_episode(
    scenario: ScenarioConfig,
    *,
    master_seed: int,
    subject_agent: BaseAgent,
    episode_seconds: int | None = None,
    mm_step_ms: int = 100,
    adversary_mix: AdversaryMix | None = None,
    seed_initial_liquidity: bool = True,
) -> WorldEpisodeResult:
    """Execute one full multi-agent Arena simulation and return subject metrics."""
    mix = adversary_mix or AdversaryMix()
    ep_s = episode_seconds if episode_seconds is not None else scenario.episode_seconds
    horizon_ns = ep_s * NS_PER_SECOND
    streams = RngStreams(master_seed)

    fundamental: FundamentalPath = simulate_fundamental(
        scenario, streams.spawn("fundamental"), horizon_ns=horizon_ns, step_ms=10
    )
    arena = Arena(scenario, master_seed=master_seed, check_conservation=True)
    if seed_initial_liquidity:
        _seed_initial_book(arena, scenario)

    subject_fills: list[Fill] = []
    agents = _register_world_agents(arena, scenario, streams, mix, subject_agent, subject_fills)

    last_mid_box = [scenario.initial_price]
    mid_times: list[int] = [0]
    mid_values: list[float] = [scenario.initial_price]
    subj_equities: list[float] = [scenario.starting_capital]
    subj_peak_eq = [scenario.starting_capital]
    subj_max_dd = [0.0]
    subj_max_inv = [0]
    subj_cancels = [0]
    subj_steps = [0, 0]  # [quoted_steps, total_steps]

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
        agent_obj, needs_oracle = agents[aid]
        oracle: OracleView | None = None
        if needs_oracle:
            lead_ns = round(scenario.informed_lead_ms * NS_PER_MS)
            oracle = OracleView(
                fundamental_price=fundamental.value_at(ts_ns),
                lead_fundamental_price=fundamental.oracle_future_value(ts_ns, lead_ns),
                recent_jump_ticks=fundamental.recent_jump_ticks(ts_ns, 200 * NS_PER_MS),
            )
        acts = agent_obj.on_step(ts_ns, view, oracle)
        if aid == subject_agent.agent_id:
            eq_now = scenario.starting_capital + acc.cash + acc.inventory * last_mid_box[0]
            subj_equities.append(eq_now)
            if eq_now > subj_peak_eq[0]:
                subj_peak_eq[0] = eq_now
            dd_now = (subj_peak_eq[0] - eq_now) / max(1e-6, scenario.starting_capital) * 100.0
            if dd_now > subj_max_dd[0]:
                subj_max_dd[0] = dd_now
            if abs(acc.inventory) > subj_max_inv[0]:
                subj_max_inv[0] = abs(acc.inventory)
            subj_cancels[0] += sum(1 for a in acts if isinstance(a, CancelAction))
            subj_steps[1] += 1
            if any(isinstance(a, SubmitAction) for a in acts):
                subj_steps[0] += 1
        _apply_actions(a_ref, aid, acts)

    step_ns = mm_step_ms * NS_PER_MS
    non_noise_ids = [aid for aid in agents if aid != "noise"]
    n_non_noise = max(1, len(non_noise_ids))
    for idx, aid in enumerate(non_noise_ids):
        # Stagger agent phases to avoid same-timestamp stale-quote overwrites
        phase_ns = (idx * step_ns) // n_non_noise
        for ts_ns in range(phase_ns, horizon_ns, step_ns):
            arena.schedule_callback(ts_ns, partial(_invoke, aid))

    flow_times = _build_flow_times(scenario, horizon_ns, streams.spawn("flow:arrivals"))
    flow_selector = streams.spawn("flow:select")
    for ts_ns_np in flow_times:
        ts_ns = int(ts_ns_np)
        u = float(flow_selector.uniform())
        if "informed" in agents and u < scenario.informed_share:
            aid = "informed"
        elif "camouflage" in agents and u < scenario.informed_share + 0.25:
            aid = "camouflage"
        else:
            aid = "noise"
        arena.schedule_callback(ts_ns, partial(_invoke, aid))

    res = arena.run(until_ns=horizon_ns)
    final_mid = arena.book.mid_price() or last_mid_box[0]
    subj_acc = res.accounts[subject_agent.agent_id]
    pnl = subj_acc.cash + subj_acc.inventory * final_mid

    fill_recs = tuple(
        EpisodeFillRecord(
            fill=f,
            markout_200ms=_signed_markout(
                f, _mid_at_or_after(mid_times, mid_values, f.ts_sim_ns + 200 * NS_PER_MS)
            ),
            markout_1s=_signed_markout(
                f, _mid_at_or_after(mid_times, mid_values, f.ts_sim_ns + NS_PER_SECOND)
            ),
            markout_5s=_signed_markout(
                f, _mid_at_or_after(mid_times, mid_values, f.ts_sim_ns + 5 * NS_PER_SECOND)
            ),
        )
        for f in subject_fills
    )
    n_f = len(fill_recs)
    mtm_sharpe, mtm_sortino, step_cvar_5, fill_rate, quote_uptime = compute_episode_perf_stats(
        subj_equities,
        step_ms=mm_step_ms,
        fill_count=n_f,
        episode_seconds=ep_s,
        quoted_steps=subj_steps[0],
        total_steps=subj_steps[1],
    )

    return WorldEpisodeResult(
        subject_id=subject_agent.agent_id,
        pnl=pnl,
        final_inventory=subj_acc.inventory,
        final_cash=subj_acc.cash,
        final_mid=final_mid,
        fill_count=n_f,
        mean_markout_200ms=(sum(r.markout_200ms for r in fill_recs) / n_f if n_f else 0.0),
        mean_markout_1s=(sum(r.markout_1s for r in fill_recs) / n_f if n_f else 0.0),
        mean_markout_5s=(sum(r.markout_5s for r in fill_recs) / n_f if n_f else 0.0),
        journal_hash=res.journal_hash,
        state_hash=res.state_hash,
        fill_records=fill_recs,
        accounts=res.accounts,
        max_drawdown_pct=subj_max_dd[0],
        max_abs_inventory=max(subj_max_inv[0], abs(subj_acc.inventory)),
        mtm_sharpe=mtm_sharpe,
        cancels_sent=subj_cancels[0],
        mtm_sortino=mtm_sortino,
        step_cvar_5=step_cvar_5,
        fill_rate_per_min=fill_rate,
        quote_uptime_pct=quote_uptime,
    )
