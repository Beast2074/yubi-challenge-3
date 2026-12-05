"""Tests for Phase P9 red-team adversary search and split isolation guards."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from aegis.core.config import EvalConfig, ScenarioConfig
from aegis.eval.redteam import (
    REPO_ROOT,
    RedTeamParams,
    _assert_seed_split,
    build_redteam_scenario,
    evaluate_redteam_profile,
)
from aegis.eval.runner import load_base_config


def test_redteam_seed_split_guard_and_scenario_clamp() -> None:
    eval_cfg = EvalConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))
    )
    _assert_seed_split(eval_cfg, [eval_cfg.seeds_val.start], "val")
    with pytest.raises(ValueError, match="outside 'val' range"):
        _assert_seed_split(eval_cfg, [eval_cfg.seeds_test.start], "val")

    cfg = load_base_config()
    params = RedTeamParams(
        informed_share=0.99,
        sweeper_rate=0.50,
        momentum_ignition_rate=0.40,
        quote_stuffer_rate=0.30,
        jump_intensity=0.25,
        base_volatility=0.04,
    )
    sc = build_redteam_scenario(cfg.scenario, params)
    assert isinstance(sc, ScenarioConfig)
    assert sc.informed_share == 0.35
    assert sc.latency_arb_enabled is True


def test_redteam_profile_eval_deterministic() -> None:
    cfg = load_base_config()
    params = RedTeamParams(
        informed_share=0.20,
        sweeper_rate=0.40,
        momentum_ignition_rate=0.30,
        quote_stuffer_rate=0.20,
        jump_intensity=0.25,
        base_volatility=0.035,
    )
    a5 = evaluate_redteam_profile(
        cfg, cfg.scenario, params, seeds=[1000, 1001], agent_kind="A5", episode_seconds=3
    )
    a5_repeat = evaluate_redteam_profile(
        cfg, cfg.scenario, params, seeds=[1000, 1001], agent_kind="A5", episode_seconds=3
    )
    a2 = evaluate_redteam_profile(
        cfg, cfg.scenario, params, seeds=[1000, 1001], agent_kind="A2", episode_seconds=3
    )
    assert a5 == a5_repeat
    assert a5.inv01_ok is True
    assert a2.n_episodes == 2


def test_redteam_cmaes_smoke_when_optuna_installed(tmp_path: Path) -> None:
    pytest.importorskip("optuna")
    pytest.importorskip("cmaes")
    from aegis.eval.redteam import run_redteam_cmaes

    out = run_redteam_cmaes(n_trials=8, episode_seconds=3, output_path=tmp_path / "redteam.json")
    assert out["search_seeds_split"] == "val"
    assert out["all_inv01_compliant"] is True
    assert (tmp_path / "redteam.json").is_file()
