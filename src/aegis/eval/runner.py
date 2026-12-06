"""Orchestration runner for bench, stress, replay verification, and full test evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import yaml

from aegis.agents.aegis_agent import DEFAULT_TOXICITY_WEIGHTS_PATH
from aegis.core.config import AegisConfig, EvalConfig, ScenarioConfig
from aegis.core.hashing import compute_code_config_sha256
from aegis.eval.ablation import (
    ABLATION_VARIANTS,
    compare_ablation_paired,
    execute_parallel_tasks,
)
from aegis.eval.latency_bench import LatencyBenchResult, run_latency_benchmark
from aegis.eval.league import run_league_suite
from aegis.eval.metrics import GroupSummary, aggregate_episodes
from aegis.eval.runner_audits import (
    REPO_ROOT,
    bootstrap_mean_ci95,
    build_env_metadata,
    run_replay_verification,
    run_stress_suite,
    sha256_file_lf,
    write_json,
)
from aegis.eval.stats import holm_bonferroni, paired_bootstrap_ci, wilcoxon_signed_rank
from aegis.eval.tox_eval import evaluate_toxicity_splits

ALL_SCENARIO_NAMES: tuple[str, ...] = (
    "calm",
    "volatile",
    "high_informed",
    "momentum_ignition",
    "quote_stuffing",
    "ood_stress",
    "regime_switching",
    "toxicity_camouflage",
)


def load_base_config() -> AegisConfig:
    """Load validated base AegisConfig (`configs/quick.yaml`)."""
    raw = yaml.safe_load((REPO_ROOT / "configs" / "quick.yaml").read_text(encoding="utf-8"))
    return AegisConfig.model_validate(raw)


def load_all_scenarios() -> list[ScenarioConfig]:
    """Load all 8 validated scenario YAML configs."""
    out: list[ScenarioConfig] = []
    for name in ALL_SCENARIO_NAMES:
        raw = yaml.safe_load(
            (REPO_ROOT / "configs" / "scenarios" / f"{name}.yaml").read_text(encoding="utf-8")
        )
        out.append(ScenarioConfig.model_validate(raw))
    return out


def run_eval_pipeline(
    mode: str,
    *,
    output_dir: Path,
    episode_seconds_override: int | None = None,
) -> dict[str, object]:
    """Execute `bench` or `full` held-out test evaluation and emit provenance JSONs."""
    cfg = load_base_config()
    eval_cfg: EvalConfig = cfg.eval
    all_scenarios = load_all_scenarios()

    if mode == "bench":
        scenarios = [s for s in all_scenarios if s.name in {"calm", "high_informed", "ood_stress"}]
        main_seeds = list(
            range(eval_cfg.seeds_test.start, eval_cfg.seeds_test.start + eval_cfg.quick_seeds)
        )
        ablation_seeds = main_seeds
        ep_sec = episode_seconds_override or eval_cfg.quick_episode_seconds
        league_seeds = main_seeds[:5]
    elif mode == "full":
        scenarios = all_scenarios
        main_seeds = list(
            range(eval_cfg.seeds_test.start, eval_cfg.seeds_test.start + eval_cfg.full_seeds)
        )
        ablation_seeds = list(range(eval_cfg.seeds_test.start, eval_cfg.seeds_test.start + 30))
        ep_sec = episode_seconds_override or eval_cfg.full_episode_seconds
        league_seeds = list(range(eval_cfg.seeds_test.start, eval_cfg.seeds_test.start + 15))
    else:
        raise ValueError(f"Unsupported eval pipeline mode: {mode!r}")

    for s in main_seeds:
        if not eval_cfg.seeds_test.contains(s):
            raise ValueError(f"Evaluation seed {s} outside seeds_test")

    lat_bench: LatencyBenchResult = run_latency_benchmark(cfg)
    base_d = cfg.model_dump(mode="python")

    ablation_tasks: list[tuple[str, dict[str, Any], dict[str, Any], int, int]] = [
        (variant, sc.model_dump(mode="python"), base_d, s, ep_sec)
        for variant in ABLATION_VARIANTS
        for sc in scenarios
        for s in ablation_seeds
    ]
    extra_seeds = [s for s in main_seeds if s not in set(ablation_seeds)]
    extra_tasks: list[tuple[str, dict[str, Any], dict[str, Any], int, int]] = [
        ("A5", sc.model_dump(mode="python"), base_d, s, ep_sec)
        for sc in scenarios
        for s in extra_seeds
    ]

    ablation_episodes = execute_parallel_tasks(ablation_tasks)
    extra_a5_episodes = execute_parallel_tasks(extra_tasks)
    all_a5_episodes = [e for e in ablation_episodes if e.agent == "A5"] + extra_a5_episodes

    a5_groups: list[GroupSummary] = [
        aggregate_episodes("A5", sc.name, [e for e in all_a5_episodes if e.scenario == sc.name])
        for sc in scenarios
    ]
    ablation_groups: list[GroupSummary] = [
        aggregate_episodes(
            variant, "ALL_PAIRED", [e for e in ablation_episodes if e.agent == variant]
        )
        for variant in ABLATION_VARIANTS
    ]
    ablation_stats = compare_ablation_paired(
        ablation_episodes,
        target="A5",
        baselines=("A0", "A1", "A2", "A3", "A4"),
        n_resamples=eval_cfg.bootstrap_resamples,
    )

    league_scenarios = [
        s for s in scenarios if s.name in {"calm", "high_informed", "volatile", "ood_stress"}
    ]
    league_standings = run_league_suite(cfg, league_scenarios, league_seeds, episode_seconds=120)
    replay_audit = run_replay_verification(cfg)
    stress_res = run_stress_suite(cfg, output_dir=output_dir)

    scen_ci95: list[dict[str, object]] = []
    per_sc_vs_a0_raw: list[tuple[str, float, float, float, float, float, int]] = []
    for sc in scenarios:
        sc_vals = [e.pnl for e in all_a5_episodes if e.scenario == sc.name]
        lo95, hi95 = bootstrap_mean_ci95(sc_vals)
        scen_ci95.append(
            {
                "scenario": sc.name,
                "n_seeds": len(sc_vals),
                "mean_pnl": round(float(np.mean(sc_vals)), 4),
                "ci_low_95": lo95,
                "ci_high_95": hi95,
                "strictly_positive_ci": lo95 > 0.0,
            }
        )
        a5_map = {
            e.seed: e.pnl for e in ablation_episodes if e.scenario == sc.name and e.agent == "A5"
        }
        a0_map = {
            e.seed: e.pnl for e in ablation_episodes if e.scenario == sc.name and e.agent == "A0"
        }
        common = sorted(set(a5_map) & set(a0_map))
        if common:
            v5 = [a5_map[s] for s in common]
            v0 = [a0_map[s] for s in common]
            md, medd, plo, phi = paired_bootstrap_ci(v5, v0, n_resamples=10_000, seed=42)
            _, pr = wilcoxon_signed_rank(v5, v0)
            per_sc_vs_a0_raw.append((sc.name, md, medd, plo, phi, pr, len(common)))

    holm_adj = holm_bonferroni([r[5] for r in per_sc_vs_a0_raw])
    per_scen_vs_a0 = [
        {
            "scenario": name,
            "n_pairs": n_p,
            "mean_diff": round(md, 4),
            "median_diff": round(medd, 4),
            "ci_low_95": round(plo, 4),
            "ci_high_95": round(phi, 4),
            "p_value_raw": pr,
            "p_value_holm": pa,
        }
        for (name, md, medd, plo, phi, pr, n_p), pa in zip(per_sc_vs_a0_raw, holm_adj, strict=True)
    ]

    tox_eval = evaluate_toxicity_splits(
        cfg, scenarios, seeds=main_seeds, episode_seconds=min(120, ep_sec)
    )
    env_meta = build_env_metadata()
    manifest = {
        "mode": mode,
        "seed_range": [main_seeds[0], main_seeds[-1]],
        "n_main_seeds": len(main_seeds),
        "n_ablation_seeds": len(ablation_seeds),
        "n_scenarios": len(scenarios),
        "episode_seconds": ep_sec,
        "total_a5_episodes": len(all_a5_episodes),
        "total_ablation_episodes": len(ablation_episodes),
        "toxicity_weights_sha256": sha256_file_lf(DEFAULT_TOXICITY_WEIGHTS_PATH),
        "code_config_sha256": compute_code_config_sha256(REPO_ROOT),
        "scenario_names": [s.name for s in scenarios],
        "env": env_meta,
    }
    submission_numbers = {
        "mode": mode,
        "n_test_seeds": len(main_seeds),
        "n_scenarios": len(scenarios),
        "episode_seconds": ep_sec,
        "a5_by_scenario": [g.to_dict() for g in a5_groups],
        "scenario_ci_95": scen_ci95,
        "per_scenario_a5_vs_a0": per_scen_vs_a0,
        "ablation_overall": [g.to_dict() for g in ablation_groups],
        "ablation_paired_stats": [c.to_dict() for c in ablation_stats],
        "league_standings": [s.to_dict() for s in league_standings],
        "latency_bench": lat_bench.to_dict(),
        "replay_audit": replay_audit,
        "stress_summary": stress_res,
        "toxicity_eval": tox_eval,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "env.json", env_meta)
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "results.json", [e.to_dict() for e in all_a5_episodes])
    write_json(output_dir / "ablation.json", [e.to_dict() for e in ablation_episodes])
    write_json(output_dir / "league.json", [s.to_dict() for s in league_standings])
    write_json(output_dir / "submission_numbers.json", submission_numbers)
    return submission_numbers


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint guarded cleanly under `if __name__ == '__main__'` for multiprocessing."""
    parser = argparse.ArgumentParser(prog="aegis.eval.runner")
    parser.add_argument("command", choices=["bench", "stress", "full", "replay"])
    parser.add_argument("--episode-seconds", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_base_config()
    if args.command == "replay":
        res = run_replay_verification(cfg)
        sys.stdout.write(
            orjson.dumps(res, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS).decode("utf-8")
            + "\n"
        )
        return 0
    if args.command == "stress":
        res = run_stress_suite(cfg, output_dir=REPO_ROOT / "artifacts" / "stress")
        sys.stdout.write(
            orjson.dumps(res, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS).decode("utf-8")
            + "\n"
        )
        return 0
    out_dir = REPO_ROOT / "artifacts" / args.command
    summary = run_eval_pipeline(
        args.command, output_dir=out_dir, episode_seconds_override=args.episode_seconds
    )
    sys.stdout.write(
        orjson.dumps(
            {
                "mode": args.command,
                "a5_by_scenario": summary["a5_by_scenario"],
                "latency_bench": summary["latency_bench"],
                "replay_audit": summary["replay_audit"],
            },
            option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS,
        ).decode("utf-8")
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
