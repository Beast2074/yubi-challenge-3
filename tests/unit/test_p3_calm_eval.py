"""End-to-end calm validation evaluation of A0, A1 (AS), and A2 (GLFT) in Arena."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from aegis.agents.arena_sim import AdversaryMix, run_world_episode
from aegis.agents.baselines import SymmetricMM
from aegis.agents.policy_agent import PolicyAgent
from aegis.core.config import EvalConfig, ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.strategy.policy import PolicyConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
CALM_SCENARIO = REPO_ROOT / "configs" / "scenarios" / "calm.yaml"
EVAL_CFG = REPO_ROOT / "configs" / "eval.yaml"


def test_p3_as_and_glft_run_deterministically_on_calm_val_seeds() -> None:
    """Run A0, A1 (AS), A2 (GLFT) across calm validation seeds and check stability."""
    scenario = ScenarioConfig.model_validate(
        yaml.safe_load(CALM_SCENARIO.read_text(encoding="utf-8"))
    )
    eval_cfg = EvalConfig.model_validate(yaml.safe_load(EVAL_CFG.read_text(encoding="utf-8")))
    mix = AdversaryMix(
        enable_informed=True,
        enable_camouflage=False,
        enable_momentum_ignition=False,
        enable_quote_stuffer=False,
        enable_sweeper=False,
        enable_latency_arb=False,
        enable_rivals=True,
    )
    pnls: dict[str, list[float]] = {"A0": [], "A1_AS": [], "A2_GLFT": []}
    fills: dict[str, list[int]] = {"A0": [], "A1_AS": [], "A2_GLFT": []}

    last_glft_res = None
    for seed in [1000, 1001, 1002, 1003, 1004]:
        assert eval_cfg.seeds_val.contains(seed)
        rng_a0 = RngStreams(seed).spawn("a0")
        res_a0 = run_world_episode(
            scenario,
            master_seed=seed,
            subject_agent=SymmetricMM("subject", rng_a0),
            episode_seconds=60,
            adversary_mix=mix,
        )
        pnls["A0"].append(res_a0.pnl)
        fills["A0"].append(res_a0.fill_count)

        for label, mode in [("A1_AS", "AS"), ("A2_GLFT", "GLFT")]:
            pol_cfg = PolicyConfig(
                mode=mode,
                tick_size=scenario.tick_size,
                lot_size=scenario.lot_size,
                initial_price=scenario.initial_price,
                q_max=50,
                gamma=0.15,
            )
            agent = PolicyAgent("subject", RngStreams(seed).spawn(label), pol_cfg)
            res = run_world_episode(
                scenario,
                master_seed=seed,
                subject_agent=agent,
                episode_seconds=60,
                adversary_mix=mix,
            )
            pnls[label].append(res.pnl)
            fills[label].append(res.fill_count)
            assert abs(res.final_inventory) <= 50
            assert agent.decisions_count > 100
            assert agent.last_decision is not None
            if seed == 1000 and mode == "GLFT":
                last_glft_res = res

    assert last_glft_res is not None
    pol_cfg2 = PolicyConfig(
        mode="GLFT",
        tick_size=scenario.tick_size,
        lot_size=scenario.lot_size,
        initial_price=scenario.initial_price,
        q_max=50,
        gamma=0.15,
    )
    agent2 = PolicyAgent("subject", RngStreams(1000).spawn("A2_GLFT"), pol_cfg2)
    res2 = run_world_episode(
        scenario,
        master_seed=1000,
        subject_agent=agent2,
        episode_seconds=60,
        adversary_mix=mix,
    )
    assert res2.journal_hash == last_glft_res.journal_hash
    assert res2.state_hash == last_glft_res.state_hash

    for k in pnls:
        assert all(np.isfinite(p) for p in pnls[k])
        assert sum(fills[k]) >= 10, f"{k} got too few fills: {fills[k]}"

    assert float(np.mean(pnls["A1_AS"])) > float(np.mean(pnls["A0"]))
    assert float(np.mean(pnls["A2_GLFT"])) > float(np.mean(pnls["A0"]))
    assert float(np.mean(pnls["A2_GLFT"])) > 0.0
