"""Adversarial validation tests for P5 toxicity robustness (ToxicityCamouflage & OOD)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from aegis.agents.aegis_agent import AegisAgent
from aegis.agents.arena_sim import run_world_episode
from aegis.core.config import AegisConfig, ScenarioConfig
from aegis.core.rng import RngStreams

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_toxicity_model_resists_camouflage_poisoning_and_improves_ood_stress() -> None:
    """Validate online calibration resists ToxicityCamouflage and strongly lifts OOD defense."""
    cfg_base = AegisConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs" / "quick.yaml").read_text(encoding="utf-8"))
    )
    camo_sc = ScenarioConfig.model_validate(
        yaml.safe_load(
            (REPO_ROOT / "configs" / "scenarios" / "toxicity_camouflage.yaml").read_text(
                encoding="utf-8"
            )
        )
    )
    ood_sc = ScenarioConfig.model_validate(
        yaml.safe_load(
            (REPO_ROOT / "configs" / "scenarios" / "ood_stress.yaml").read_text(encoding="utf-8")
        )
    )

    camo_mo_a2: list[float] = []
    camo_mo_a3: list[float] = []
    ood_pnl_a2: list[float] = []
    ood_pnl_a3: list[float] = []
    ood_mo_a2: list[float] = []
    ood_mo_a3: list[float] = []

    for seed in range(1000, 1016):
        assert cfg_base.eval.seeds_val.contains(seed)
        for sc, mo_list_a2, mo_list_a3, pnl_list_a2, pnl_list_a3 in [
            (camo_sc, camo_mo_a2, camo_mo_a3, None, None),
            (ood_sc, ood_mo_a2, ood_mo_a3, ood_pnl_a2, ood_pnl_a3),
        ]:
            ep_cfg = cfg_base.model_copy(update={"master_seed": seed, "scenario": sc})
            ag2 = AegisAgent(
                "subject", RngStreams(seed).spawn("sub"), config=ep_cfg, use_toxicity=False
            )
            ag3 = AegisAgent(
                "subject", RngStreams(seed).spawn("sub"), config=ep_cfg, use_toxicity=True
            )
            r2 = run_world_episode(sc, master_seed=seed, subject_agent=ag2, episode_seconds=45)
            r3 = run_world_episode(sc, master_seed=seed, subject_agent=ag3, episode_seconds=45)
            mo_list_a2.append(r2.mean_markout_1s)
            mo_list_a3.append(r3.mean_markout_1s)
            if pnl_list_a2 is not None and pnl_list_a3 is not None:
                pnl_list_a2.append(r2.pnl)
                pnl_list_a3.append(r3.pnl)
            assert ag3.policy.toxicity is not None
            assert np.isfinite(ag3.policy.toxicity.platt_a)
            assert np.isfinite(ag3.policy.toxicity.platt_b)
            assert abs(r3.final_inventory) <= ep_cfg.risk.q_max

    # Camouflage test: A3 improves markout selection without poisoning breakdown
    assert float(np.mean(camo_mo_a3)) > float(np.mean(camo_mo_a2))
    assert float(np.mean(camo_mo_a3)) > 0.0
    # OOD stress: A3 dramatically outperforms no-toxicity A2 on both PnL and markout
    assert float(np.mean(ood_pnl_a3)) > float(np.mean(ood_pnl_a2))
    assert float(np.mean(ood_mo_a3)) > float(np.mean(ood_mo_a2))
