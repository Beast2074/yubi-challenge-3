"""Ablation suite runners and statistical hypothesis comparison (A0..A5)."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from aegis.agents.aegis_agent import AegisAgent
from aegis.agents.arena_sim import run_world_episode
from aegis.agents.base import BaseAgent
from aegis.agents.baselines import SymmetricMM
from aegis.agents.policy_agent import PolicyAgent
from aegis.core.config import AegisConfig, ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.eval.metrics import EpisodeSummary
from aegis.eval.stats import (
    PairedComparison,
    holm_bonferroni,
    paired_bootstrap_ci,
    wilcoxon_signed_rank,
)
from aegis.strategy.policy import PolicyConfig

ABLATION_VARIANTS: tuple[str, ...] = ("A0", "A1", "A2", "A3", "A4", "A5")


def build_ablation_agent(variant: str, cfg: AegisConfig, *, seed: int) -> BaseAgent:
    """Instantiate one of `{A0, A1, A2, A3, A4, A5}` deterministically from `seed`."""
    rng = RngStreams(seed).spawn("subject")
    if variant == "A0":
        return SymmetricMM("subject", rng)
    if variant == "A1":
        pol_cfg = PolicyConfig(
            mode="AS",
            tick_size=cfg.scenario.tick_size,
            lot_size=cfg.scenario.lot_size,
            initial_price=cfg.scenario.initial_price,
            q_max=cfg.risk.q_max,
            gamma=0.15,
            vol_halflife_events=cfg.agent.ewma_vol_halflife_events,
            collar_ticks=cfg.risk.price_collar_ticks,
        )
        return PolicyAgent("subject", rng, policy_config=pol_cfg)
    if variant == "A2":
        return AegisAgent(
            "subject", rng, config=cfg, use_toxicity=False, enable_bandit=False, enable_pi=False
        )
    if variant == "A3":
        return AegisAgent(
            "subject", rng, config=cfg, use_toxicity=True, enable_bandit=False, enable_pi=False
        )
    if variant == "A4":
        return AegisAgent(
            "subject", rng, config=cfg, use_toxicity=True, enable_bandit=True, enable_pi=False
        )
    if variant == "A5":
        return AegisAgent(
            "subject", rng, config=cfg, use_toxicity=True, enable_bandit=True, enable_pi=True
        )
    raise ValueError(f"Unknown ablation variant: {variant!r}")


def run_ablation_task(task: tuple[str, dict[str, Any], dict[str, Any], int, int]) -> EpisodeSummary:
    """Top-level picklable worker executing one `(variant, scenario, seed)` simulation."""
    variant, scen_dict, base_cfg_dict, seed, episode_seconds = task
    sc = ScenarioConfig.model_validate(scen_dict)
    base_cfg = AegisConfig.model_validate(base_cfg_dict)
    ep_cfg = base_cfg.model_copy(update={"master_seed": seed, "scenario": sc})

    agent = build_ablation_agent(variant, ep_cfg, seed=seed)
    ep = run_world_episode(
        sc, master_seed=seed, subject_agent=agent, episode_seconds=episode_seconds
    )

    if isinstance(agent, AegisAgent):
        cancels = agent.fsm.total_cancels_requested
        ks_state = agent.gov_state.kill_switch.state.value
        tox_tier = agent.last_decision.tox_tier if agent.last_decision is not None else "OFF"
        tox_ece = agent.policy.toxicity.last_ece if agent.policy.toxicity is not None else 0.0
        uptime_pct = (
            agent.last_adaptation.rolling_uptime * 100.0
            if agent.last_adaptation is not None
            else 100.0
        )
    else:
        cancels = ep.cancels_sent
        ks_state = "NONE"
        tox_tier = "OFF"
        tox_ece = 0.0
        uptime_pct = ep.quote_uptime_pct

    ctf = float(cancels) / float(max(1, ep.fill_count))
    return EpisodeSummary(
        agent=variant,
        scenario=sc.name,
        seed=seed,
        episode_seconds=episode_seconds,
        pnl=round(ep.pnl, 6),
        mtm_sharpe=round(ep.mtm_sharpe, 4),
        max_drawdown_pct=round(ep.max_drawdown_pct, 6),
        final_inventory=ep.final_inventory,
        max_abs_inventory=ep.max_abs_inventory,
        fill_count=ep.fill_count,
        cancels_sent=cancels,
        cancel_to_fill_ratio=round(ctf, 4),
        mean_markout_200ms=round(ep.mean_markout_200ms, 6),
        mean_markout_1s=round(ep.mean_markout_1s, 6),
        mean_markout_5s=round(ep.mean_markout_5s, 6),
        uptime_pct=round(uptime_pct, 2),
        kill_switch_state=ks_state,
        tox_tier=tox_tier,
        tox_ece=round(tox_ece, 6),
        journal_hash=ep.journal_hash,
        state_hash=ep.state_hash,
        mtm_sortino=round(ep.mtm_sortino, 4),
        step_cvar_5=round(ep.step_cvar_5, 6),
        fill_rate_per_min=round(ep.fill_rate_per_min, 3),
    )


def execute_parallel_tasks(
    tasks: Sequence[tuple[str, dict[str, Any], dict[str, Any], int, int]],
    *,
    max_workers: int | None = None,
) -> list[EpisodeSummary]:
    """Execute simulation tasks deterministically using bounded worker pool."""
    if not tasks:
        return []
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    cpu_n = os.cpu_count() or 4
    cgroup_max = os.path.join("/sys/fs/cgroup", "cpu.max")
    if os.path.isfile(cgroup_max):
        with open(cgroup_max, encoding="utf-8") as fh:
            parts = fh.read().strip().split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
            cpu_n = max(1, round(int(parts[0]) / int(parts[1])))
    cap = 8 if sys.platform == "win32" else 16
    workers = (
        max_workers if max_workers is not None else max(1, min(len(tasks), cap, max(1, cpu_n)))
    )
    if workers <= 1 or len(tasks) <= 2:
        return [run_ablation_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_ablation_task, tasks, chunksize=4))


def compare_ablation_paired(
    episodes: Sequence[EpisodeSummary],
    *,
    target: str = "A5",
    baselines: Sequence[str] = ("A0", "A1", "A2", "A3", "A4"),
    n_resamples: int = 10_000,
) -> list[PairedComparison]:
    """Compare `target` vs baselines over matched `(scenario, seed)` pairs with Holm correction."""
    by_key: dict[tuple[str, str, int], EpisodeSummary] = {
        (e.agent, e.scenario, e.seed): e for e in episodes
    }
    target_keys = sorted((e.scenario, e.seed) for e in episodes if e.agent == target)

    raw_rows: list[tuple[str, float, float, float, float, float, float, int]] = []
    for base in baselines:
        vals_a: list[float] = []
        vals_b: list[float] = []
        for scen, seed in target_keys:
            ea = by_key.get((target, scen, seed))
            eb = by_key.get((base, scen, seed))
            if ea is not None and eb is not None:
                vals_a.append(ea.pnl)
                vals_b.append(eb.pnl)
        if not vals_a:
            continue
        mean_d, med_d, lo_95, hi_95 = paired_bootstrap_ci(
            vals_a, vals_b, n_resamples=n_resamples, seed=42
        )
        w_stat, p_raw = wilcoxon_signed_rank(vals_a, vals_b)
        raw_rows.append((base, mean_d, med_d, lo_95, hi_95, w_stat, p_raw, len(vals_a)))

    adj_p = holm_bonferroni([r[6] for r in raw_rows])
    return [
        PairedComparison(
            label_a=target,
            label_b=base,
            n_pairs=n_p,
            mean_diff=round(mean_d, 4),
            median_diff=round(med_d, 4),
            ci_low_95=round(lo_95, 4),
            ci_high_95=round(hi_95, 4),
            wilcoxon_w=round(w_stat, 2),
            p_value_raw=p_raw,
            p_value_holm=p_h,
        )
        for (base, mean_d, med_d, lo_95, hi_95, w_stat, p_raw, n_p), p_h in zip(
            raw_rows, adj_p, strict=True
        )
    ]
