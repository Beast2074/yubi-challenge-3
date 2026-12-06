"""Optuna CMA-ES red-team adversary hardening on validation seeds cleanly (P9)."""

from __future__ import annotations

import argparse
import importlib
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import yaml

from aegis.agents.aegis_agent import AegisAgent
from aegis.agents.arena_sim import run_world_episode
from aegis.core.config import AegisConfig, EvalConfig, ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.eval.ablation import build_ablation_agent
from aegis.eval.runner import load_base_config
from aegis.eval.runner_audits import REPO_ROOT
from aegis.toxicity.model import ToxicityWeights

DEFAULT_REDTEAM_OUT = REPO_ROOT / "artifacts" / "full" / "redteam.json"


@dataclass(frozen=True, slots=True)
class RedTeamParams:
    """Bounded continuous adversary stress parameters explored by CMA-ES."""

    informed_share: float
    sweeper_rate: float
    momentum_ignition_rate: float
    quote_stuffer_rate: float
    jump_intensity: float
    base_volatility: float


@dataclass(frozen=True, slots=True)
class RedTeamEvalSummary:
    """Evaluated agent statistics under one adversary profile."""

    agent_label: str
    n_episodes: int
    mean_pnl: float
    median_pnl: float
    worst_pnl: float
    mean_markout_1s: float
    worst_max_dd_pct: float
    max_abs_inventory: int
    q_max: int
    inv01_ok: bool
    objective_score: float


def build_redteam_scenario(base: ScenarioConfig, params: RedTeamParams) -> ScenarioConfig:
    """Apply bounded adversary parameters onto a base ScenarioConfig cleanly."""
    return base.model_copy(
        update={
            "name": "redteam_cmaes",
            "informed_share": float(np.clip(params.informed_share, 0.0, 0.35)),
            "sweeper_rate": float(np.clip(params.sweeper_rate, 0.0, 0.80)),
            "momentum_ignition_rate": float(np.clip(params.momentum_ignition_rate, 0.0, 0.80)),
            "quote_stuffer_rate": float(np.clip(params.quote_stuffer_rate, 0.0, 0.80)),
            "jump_intensity": float(np.clip(params.jump_intensity, 0.01, 0.80)),
            "base_volatility": float(np.clip(params.base_volatility, 0.005, 0.08)),
            "latency_arb_enabled": True,
        }
    )


def _assert_seed_split(eval_cfg: EvalConfig, seeds: list[int], expected: str) -> None:
    target = {
        "train": eval_cfg.seeds_train,
        "val": eval_cfg.seeds_val,
        "test": eval_cfg.seeds_test,
    }[expected]
    for s in seeds:
        if not target.contains(s):
            raise ValueError(f"Seed {s} is outside {expected!r} range")


def evaluate_redteam_profile(
    cfg: AegisConfig,
    base_scenario: ScenarioConfig,
    params: RedTeamParams,
    *,
    seeds: list[int],
    agent_kind: str = "A5",
    episode_seconds: int = 60,
    toxicity_weights: ToxicityWeights | None = None,
) -> RedTeamEvalSummary:
    """Evaluate A5 or baseline variant under one adversary profile across exact `seeds`."""
    sc = build_redteam_scenario(base_scenario, params)
    pnls: list[float] = []
    mos: list[float] = []
    dds: list[float] = []
    max_invs: list[int] = []

    for seed in seeds:
        ep_cfg = cfg.model_copy(update={"master_seed": seed, "scenario": sc})
        agent = (
            AegisAgent(
                "subject",
                RngStreams(seed).spawn("subject"),
                config=ep_cfg,
                use_toxicity=True,
                toxicity_weights=toxicity_weights,
                enable_bandit=True,
                enable_pi=True,
            )
            if agent_kind == "A5" and toxicity_weights is not None
            else build_ablation_agent(agent_kind, ep_cfg, seed=seed)
        )

        res = run_world_episode(
            sc, master_seed=seed, subject_agent=agent, episode_seconds=episode_seconds
        )
        pnls.append(res.pnl)
        mos.append(res.mean_markout_1s)
        dds.append(res.max_drawdown_pct)
        max_invs.append(res.max_abs_inventory)

    mean_pnl = float(np.mean(pnls))
    worst_dd = float(max(dds))
    max_inv = int(max(max_invs))
    obj = mean_pnl - 250.0 * worst_dd
    return RedTeamEvalSummary(
        agent_label=agent_kind,
        n_episodes=len(seeds),
        mean_pnl=round(mean_pnl, 4),
        median_pnl=round(float(np.median(pnls)), 4),
        worst_pnl=round(float(min(pnls)), 4),
        mean_markout_1s=round(float(np.mean(mos)), 6),
        worst_max_dd_pct=round(worst_dd, 4),
        max_abs_inventory=max_inv,
        q_max=cfg.risk.q_max,
        inv01_ok=max_inv <= cfg.risk.q_max,
        objective_score=round(obj, 4),
    )


def run_redteam_cmaes(
    *,
    n_trials: int = 24,
    episode_seconds: int = 60,
    output_path: Path = DEFAULT_REDTEAM_OUT,
) -> dict[str, Any]:
    """Run Optuna CMA-ES search purely on `seeds_val`, harden on `seeds_train`, and compare."""
    optuna = importlib.import_module("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trainer_mod = importlib.import_module("aegis.toxicity.trainer")

    cfg = load_base_config()
    raw_eval = yaml.safe_load((REPO_ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))
    eval_cfg = EvalConfig.model_validate(raw_eval)
    base_sc = ScenarioConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs" / "scenarios" / "volatile.yaml").read_text("utf-8"))
    )

    search_seeds = [eval_cfg.seeds_val.start + i for i in range(4)]
    confirm_val_seeds = [eval_cfg.seeds_val.start + 10 + i for i in range(10)]
    heldout_test_seeds = [eval_cfg.seeds_test.start + i for i in range(20)]
    _assert_seed_split(eval_cfg, search_seeds + confirm_val_seeds, "val")
    _assert_seed_split(eval_cfg, heldout_test_seeds, "test")

    def _objective(trial: Any) -> float:
        params = RedTeamParams(
            informed_share=trial.suggest_float("informed_share", 0.05, 0.30),
            sweeper_rate=trial.suggest_float("sweeper_rate", 0.05, 0.65),
            momentum_ignition_rate=trial.suggest_float("momentum_ignition_rate", 0.05, 0.65),
            quote_stuffer_rate=trial.suggest_float("quote_stuffer_rate", 0.0, 0.60),
            jump_intensity=trial.suggest_float("jump_intensity", 0.10, 0.60),
            base_volatility=trial.suggest_float("base_volatility", 0.02, 0.06),
        )
        summary = evaluate_redteam_profile(
            cfg,
            base_sc,
            params,
            seeds=search_seeds,
            agent_kind="A5",
            episode_seconds=episode_seconds,
        )
        return summary.objective_score

    sampler = optuna.samplers.CmaEsSampler(seed=42, n_startup_trials=6)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(_objective, n_trials=n_trials)

    best_p = RedTeamParams(
        informed_share=float(study.best_params["informed_share"]),
        sweeper_rate=float(study.best_params["sweeper_rate"]),
        momentum_ignition_rate=float(study.best_params["momentum_ignition_rate"]),
        quote_stuffer_rate=float(study.best_params["quote_stuffer_rate"]),
        jump_intensity=float(study.best_params["jump_intensity"]),
        base_volatility=float(study.best_params["base_volatility"]),
    )
    worst_sc = build_redteam_scenario(base_sc, best_p)

    # Retrain toxicity strictly on `seeds_train` with worst-case scenario included
    with tempfile.TemporaryDirectory() as tmpdir:
        cand_path = Path(tmpdir) / "hardened_weights.json"
        train_metrics = trainer_mod.train_and_calibrate(
            output_path=cand_path, episode_seconds=45, extra_scenarios=[worst_sc]
        )
        cand_weights = ToxicityWeights.load(cand_path)

    val_before = evaluate_redteam_profile(
        cfg,
        base_sc,
        best_p,
        seeds=confirm_val_seeds,
        agent_kind="A5",
        episode_seconds=episode_seconds,
    )
    val_after = evaluate_redteam_profile(
        cfg,
        base_sc,
        best_p,
        seeds=confirm_val_seeds,
        agent_kind="A5",
        episode_seconds=episode_seconds,
        toxicity_weights=cand_weights,
    )
    val_a2 = evaluate_redteam_profile(
        cfg,
        base_sc,
        best_p,
        seeds=confirm_val_seeds,
        agent_kind="A2",
        episode_seconds=episode_seconds,
    )

    promoted = val_after.objective_score > val_before.objective_score
    test_before = evaluate_redteam_profile(
        cfg,
        base_sc,
        best_p,
        seeds=heldout_test_seeds,
        agent_kind="A5",
        episode_seconds=episode_seconds,
    )
    test_after = evaluate_redteam_profile(
        cfg,
        base_sc,
        best_p,
        seeds=heldout_test_seeds,
        agent_kind="A5",
        episode_seconds=episode_seconds,
        toxicity_weights=cand_weights,
    )
    test_a2 = evaluate_redteam_profile(
        cfg,
        base_sc,
        best_p,
        seeds=heldout_test_seeds,
        agent_kind="A2",
        episode_seconds=episode_seconds,
    )

    payload: dict[str, Any] = {
        "n_trials": n_trials,
        "episode_seconds": episode_seconds,
        "search_seeds_split": "val",
        "search_seeds": search_seeds,
        "confirm_val_seeds": confirm_val_seeds,
        "heldout_test_seeds": heldout_test_seeds,
        "worst_case_params": asdict(best_p),
        "best_search_objective": round(float(study.best_value), 4),
        "hardened_retrain_train_metrics": asdict(train_metrics),
        "promoted_to_default_weights": promoted,
        "val_before_a5": asdict(val_before),
        "val_after_a5": asdict(val_after),
        "val_baseline_a2": asdict(val_a2),
        "heldout_test_before_a5": asdict(test_before),
        "heldout_test_after_a5": asdict(test_after),
        "heldout_test_baseline_a2": asdict(test_a2),
        "a5_beats_a2_on_test_mean_pnl": test_before.mean_pnl > test_a2.mean_pnl,
        "all_inv01_compliant": bool(
            val_before.inv01_ok
            and val_after.inv01_ok
            and test_before.inv01_ok
            and test_after.inv01_ok
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(
        orjson.dumps(payload, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase P9 red-team CMA-ES evaluation."""
    parser = argparse.ArgumentParser(prog="aegis.eval.redteam")
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--episode-seconds", type=int, default=60)
    args = parser.parse_args(argv)
    out = run_redteam_cmaes(n_trials=args.trials, episode_seconds=args.episode_seconds)
    sys.stdout.write(orjson.dumps(out, option=orjson.OPT_SORT_KEYS).decode() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
