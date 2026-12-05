"""Integration smoke tests for mvp-1: CLI overrides, rival discovery, and 50-seed run."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from aegis.agents.aegis_agent import AegisAgent
from aegis.agents.arena_sim import run_world_episode
from aegis.agents.rivals import discover_rival_classes
from aegis.cli import app
from aegis.core.config import AegisConfig, ScenarioConfig
from aegis.core.rng import RngStreams

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_rivals_plugin_autodiscovery_registers_builtins_and_dropins() -> None:
    """Auto-discovery detects built-ins and drop-in rivals in src/aegis/agents/rivals/."""
    rivals = discover_rival_classes()
    assert {
        "SymmetricMM",
        "FixedASMM",
        "PennyJumper",
        "SkewedRivalMM",
        "TightSpreadRivalMM",
    }.issubset(rivals.keys())


def test_cli_live_set_overrides_and_determinism(tmp_path: Path) -> None:
    """CLI `run` applies `--set` overrides to behavior and stays deterministic."""
    runner = CliRunner()
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    args_base = [
        "run",
        "--config",
        str(REPO_ROOT / "configs" / "quick.yaml"),
        "--set",
        "risk.q_max=15",
        "--set",
        "agent.theta_pull=0.70",
        "--set",
        "scenario.episode_seconds=20",
    ]
    r_a = runner.invoke(app, [*args_base, "--output-dir", str(out_a)])
    r_b = runner.invoke(app, [*args_base, "--output-dir", str(out_b)])
    assert r_a.exit_code == 0, r_a.output
    assert r_b.exit_code == 0, r_b.output

    sa = json.loads((out_a / "summary.json").read_text(encoding="utf-8"))
    sb = json.loads((out_b / "summary.json").read_text(encoding="utf-8"))
    assert sa["status"] == "ok"
    assert sa["q_max"] == 15
    assert abs(sa["final_inventory"]) <= 15
    assert sa["journal_hash"] == sb["journal_hash"]
    assert sa["state_hash"] == sb["state_hash"]


def test_fifty_seed_smoke_run_zero_invariant_violations() -> None:
    """50 validation-seed smoke run across scenarios verifies zero INV violations."""
    base_cfg_dict = yaml.safe_load(
        (REPO_ROOT / "configs" / "quick.yaml").read_text(encoding="utf-8")
    )
    cfg = AegisConfig.model_validate(base_cfg_dict)

    scenario_paths = [
        REPO_ROOT / "configs" / "scenarios" / "calm.yaml",
        REPO_ROOT / "configs" / "scenarios" / "volatile.yaml",
        REPO_ROOT / "configs" / "scenarios" / "high_informed.yaml",
    ]
    scenarios = [
        ScenarioConfig.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))
        for p in scenario_paths
    ]

    for idx in range(50):
        seed = 1000 + idx
        assert cfg.eval.seeds_val.contains(seed)
        sc = scenarios[idx % len(scenarios)]
        ep_cfg = cfg.model_copy(update={"master_seed": seed, "scenario": sc})
        agent = AegisAgent("subject", RngStreams(seed).spawn("subject"), config=ep_cfg)
        res = run_world_episode(
            sc,
            master_seed=seed,
            subject_agent=agent,
            episode_seconds=15,
        )
        assert abs(res.final_inventory) <= ep_cfg.risk.q_max
        assert agent.ledger.inventory == res.final_inventory
        assert abs(agent.ledger.cash - res.final_cash) < 1e-6
        assert agent.decisions_count > 50
