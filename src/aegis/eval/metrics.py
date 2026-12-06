"""Episode and aggregate performance metrics for AEGIS-MM evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class EpisodeSummary:
    """Structured per-episode performance & risk record."""

    agent: str
    scenario: str
    seed: int
    episode_seconds: int
    pnl: float
    mtm_sharpe: float
    max_drawdown_pct: float
    final_inventory: int
    max_abs_inventory: int
    fill_count: int
    cancels_sent: int
    cancel_to_fill_ratio: float
    mean_markout_200ms: float
    mean_markout_1s: float
    mean_markout_5s: float
    uptime_pct: float
    kill_switch_state: str
    tox_tier: str
    tox_ece: float
    journal_hash: str
    state_hash: str
    mtm_sortino: float = 0.0
    step_cvar_5: float = 0.0
    fill_rate_per_min: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Serialize as JSON-ready plain dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GroupSummary:
    """Aggregated distribution statistics across seeds for `(agent, scenario)`."""

    agent: str
    scenario: str
    n_seeds: int
    mean_pnl: float
    median_pnl: float
    std_pnl: float
    iqr_pnl: float
    cross_seed_sharpe: float
    mean_mtm_sharpe: float
    mean_max_dd_pct: float
    worst_max_dd_pct: float
    mean_abs_final_inv: float
    max_abs_inv: int
    mean_fills: float
    total_fills: int
    mean_cancel_to_fill: float
    mean_markout_200ms: float
    mean_markout_1s: float
    mean_markout_5s: float
    mean_uptime_pct: float
    profitable_seed_frac: float
    cvar_5_pnl: float = 0.0
    mean_mtm_sortino: float = 0.0
    mean_step_cvar_5: float = 0.0
    mean_fill_rate_per_min: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Serialize as JSON-ready plain dictionary."""
        return asdict(self)


def aggregate_episodes(
    agent: str,
    scenario: str,
    episodes: Sequence[EpisodeSummary],
) -> GroupSummary:
    """Aggregate summary statistics cleanly across `episodes`."""
    if not episodes:
        raise ValueError(f"Cannot aggregate empty episode list for {agent}/{scenario}")
    pnls = np.array([e.pnl for e in episodes], dtype=np.float64)
    mtm_sh = np.array([e.mtm_sharpe for e in episodes], dtype=np.float64)
    dds = np.array([e.max_drawdown_pct for e in episodes], dtype=np.float64)
    invs = np.array([abs(e.final_inventory) for e in episodes], dtype=np.float64)
    max_invs = [e.max_abs_inventory for e in episodes]
    fills = np.array([e.fill_count for e in episodes], dtype=np.float64)
    ctfs = np.array([e.cancel_to_fill_ratio for e in episodes], dtype=np.float64)
    mo200 = np.array([e.mean_markout_200ms for e in episodes], dtype=np.float64)
    mo1s = np.array([e.mean_markout_1s for e in episodes], dtype=np.float64)
    mo5s = np.array([e.mean_markout_5s for e in episodes], dtype=np.float64)
    upt = np.array([e.uptime_pct for e in episodes], dtype=np.float64)
    sortinos = np.array([e.mtm_sortino for e in episodes], dtype=np.float64)
    scvars = np.array([e.step_cvar_5 for e in episodes], dtype=np.float64)
    frates = np.array([e.fill_rate_per_min for e in episodes], dtype=np.float64)

    sd = float(np.std(pnls, ddof=1)) if pnls.shape[0] > 1 else 0.0
    cross_sh = float(np.mean(pnls) / sd) if sd > 1e-12 else 0.0
    q25, q75 = np.percentile(pnls, [25.0, 75.0])
    k5 = max(1, pnls.shape[0] // 20)
    cvar5 = float(np.mean(np.sort(pnls)[:k5]))

    return GroupSummary(
        agent=agent,
        scenario=scenario,
        n_seeds=len(episodes),
        mean_pnl=round(float(np.mean(pnls)), 4),
        median_pnl=round(float(np.median(pnls)), 4),
        std_pnl=round(sd, 4),
        iqr_pnl=round(float(q75 - q25), 4),
        cross_seed_sharpe=round(cross_sh, 4),
        mean_mtm_sharpe=round(float(np.mean(mtm_sh)), 4),
        mean_max_dd_pct=round(float(np.mean(dds)), 4),
        worst_max_dd_pct=round(float(np.max(dds)), 4),
        mean_abs_final_inv=round(float(np.mean(invs)), 2),
        max_abs_inv=int(max(max_invs)),
        mean_fills=round(float(np.mean(fills)), 2),
        total_fills=int(np.sum(fills)),
        mean_cancel_to_fill=round(float(np.mean(ctfs)), 3),
        mean_markout_200ms=round(float(np.mean(mo200)), 5),
        mean_markout_1s=round(float(np.mean(mo1s)), 5),
        mean_markout_5s=round(float(np.mean(mo5s)), 5),
        mean_uptime_pct=round(float(np.mean(upt)), 2),
        profitable_seed_frac=round(float(np.mean(pnls > 0.0)), 4),
        cvar_5_pnl=round(cvar5, 4),
        mean_mtm_sortino=round(float(np.mean(sortinos)), 4),
        mean_step_cvar_5=round(float(np.mean(scvars)), 6),
        mean_fill_rate_per_min=round(float(np.mean(frates)), 3),
    )
