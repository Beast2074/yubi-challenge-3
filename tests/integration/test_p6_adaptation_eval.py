"""Integration validation of Phase P6 adaptation (A3 vs A4 vs A5) across regimes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from aegis.agents.aegis_agent import AegisAgent
from aegis.agents.arena_sim import run_world_episode
from aegis.core.config import AegisConfig, ScenarioConfig
from aegis.core.rng import RngStreams

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_p6_bandit_and_pi_adapt_deterministically_on_regime_switching_and_calm() -> None:
    """Compare A3, A4, and A5 across regime-switching and calm validation episodes."""
    cfg_base = AegisConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs" / "quick.yaml").read_text(encoding="utf-8"))
    )
    reg_sc = ScenarioConfig.model_validate(
        yaml.safe_load(
            (REPO_ROOT / "configs" / "scenarios" / "regime_switching.yaml").read_text(
                encoding="utf-8"
            )
        )
    )
    calm_sc = cfg_base.scenario

    for sc, ep_s in [(reg_sc, 120), (calm_sc, 120)]:
        res_by_mode: dict[str, list[float]] = {"A3": [], "A4": [], "A5": []}
        fills_by_mode: dict[str, list[int]] = {"A3": [], "A4": [], "A5": []}

        for seed in (1000, 1001, 1002, 1003):
            assert cfg_base.eval.seeds_val.contains(seed)
            ep_cfg = cfg_base.model_copy(update={"master_seed": seed, "scenario": sc})

            ag3 = AegisAgent(
                "subject",
                RngStreams(seed).spawn("sub"),
                config=ep_cfg,
                enable_bandit=False,
                enable_pi=False,
            )
            ag4 = AegisAgent(
                "subject",
                RngStreams(seed).spawn("sub"),
                config=ep_cfg,
                enable_bandit=True,
                enable_pi=False,
            )
            ag5 = AegisAgent(
                "subject",
                RngStreams(seed).spawn("sub"),
                config=ep_cfg,
                enable_bandit=True,
                enable_pi=True,
            )

            for name, ag in [("A3", ag3), ("A4", ag4), ("A5", ag5)]:
                r = run_world_episode(sc, master_seed=seed, subject_agent=ag, episode_seconds=ep_s)
                res_by_mode[name].append(r.pnl)
                fills_by_mode[name].append(r.fill_count)
                assert abs(r.final_inventory) <= ep_cfg.risk.q_max
                assert ag.last_adaptation is not None
                if name in {"A4", "A5"}:
                    assert ag.last_adaptation.window_updates >= 3

        assert all(np.isfinite(p) for vals in res_by_mode.values() for p in vals)
        assert np.mean(fills_by_mode["A5"]) >= 30.0
        # Determinism check for full A5 stack
        ep_cfg0 = cfg_base.model_copy(update={"master_seed": 1000, "scenario": sc})
        r_a = run_world_episode(
            sc,
            master_seed=1000,
            subject_agent=AegisAgent(
                "subject",
                RngStreams(1000).spawn("sub"),
                config=ep_cfg0,
                enable_bandit=True,
                enable_pi=True,
            ),
            episode_seconds=60,
        )
        r_b = run_world_episode(
            sc,
            master_seed=1000,
            subject_agent=AegisAgent(
                "subject",
                RngStreams(1000).spawn("sub"),
                config=ep_cfg0,
                enable_bandit=True,
                enable_pi=True,
            ),
            episode_seconds=60,
        )
        assert r_a.journal_hash == r_b.journal_hash
        assert r_a.state_hash == r_b.state_hash
