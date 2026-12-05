"""Orchestration runner for bench, stress, replay verification, and full test evaluation."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numba
import numpy as np
import orjson
import pydantic
import yaml

from aegis import __version__
from aegis.agents.aegis_agent import DEFAULT_TOXICITY_WEIGHTS_PATH
from aegis.core.config import AegisConfig, EvalConfig, ScenarioConfig
from aegis.core.hashing import compute_code_config_sha256, hash_object
from aegis.core.types import Fill, Order, OrderType, Side
from aegis.eval.ablation import (
    ABLATION_VARIANTS,
    compare_ablation_paired,
    execute_parallel_tasks,
)
from aegis.eval.latency_bench import LatencyBenchResult, run_latency_benchmark
from aegis.eval.league import run_league_suite
from aegis.eval.metrics import EpisodeSummary, GroupSummary, aggregate_episodes
from aegis.eval.stats import holm_bonferroni, paired_bootstrap_ci, wilcoxon_signed_rank
from aegis.eval.tox_eval import evaluate_toxicity_splits
from aegis.exchange.engine import Arena
from aegis.gateway.replay_gateway import ReplayFillModel, ReplayGateway, frames_from_journal_bytes

REPO_ROOT = Path(__file__).resolve().parents[3]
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


def _git_sha() -> str:
    env_sha = os.environ.get("AEGIS_GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    head_file = REPO_ROOT / ".git" / "HEAD"
    if head_file.is_file():
        head_txt = head_file.read_text(encoding="utf-8").strip()
        if head_txt.startswith("ref: "):
            ref_path = REPO_ROOT / ".git" / head_txt[5:]
            if ref_path.is_file():
                return ref_path.read_text(encoding="utf-8").strip()
        elif head_txt:
            return head_txt
    return "unknown"


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return "missing"
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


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


def build_env_metadata() -> dict[str, object]:
    """Capture environment, hardware, Python, library versions, and git state (`env.json`)."""
    in_docker = Path("/.dockerenv").is_file()
    return {
        "aegis_version": __version__,
        "git_sha": _git_sha(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "in_docker": in_docker,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "pydantic": pydantic.__version__,
        "yaml": yaml.__version__,
        "orjson": orjson.__version__,
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps(payload, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2))


def run_replay_verification(cfg: AegisConfig) -> dict[str, object]:
    """Verify deterministic journal replay under both `EXACT` and `CONSERVATIVE` fill models."""
    arena = Arena(cfg.scenario, master_seed=cfg.master_seed)
    arena.register_agent("mm")
    arena.register_agent("taker")
    for i in range(60):
        ts = (i + 1) * 20_000_000
        arena.schedule_submit(
            Order(
                client_order_id=f"rp-m-{i}",
                agent_id="mm",
                side=Side.BUY if i % 2 == 0 else Side.SELL,
                price=99.99 if i % 2 == 0 else 100.01,
                qty=4,
                order_type=OrderType.LIMIT,
                ts_sim_ns=ts,
            ),
            apply_latency=False,
        )
        arena.schedule_submit(
            Order(
                client_order_id=f"rp-t-{i}",
                agent_id="taker",
                side=Side.SELL if i % 2 == 0 else Side.BUY,
                price=99.99 if i % 2 == 0 else 100.01,
                qty=2,
                order_type=OrderType.IOC,
                ts_sim_ns=ts + 1_000_000,
            ),
            apply_latency=False,
        )
    arena.run()
    frames = frames_from_journal_bytes(
        arena.journal.journal_bytes(), tick_size=cfg.scenario.tick_size
    )

    def _run_model(mode: ReplayFillModel) -> tuple[int, int, str]:
        gw = ReplayGateway(agent_id="replay_mm", frames=frames, fill_model=mode)
        fills: list[Fill] = []
        for idx, fr in enumerate(frames[:40]):
            gw.step_to(fr.ts_sim_ns)
            if idx % 2 == 0:
                gw.submit(
                    Order(
                        client_order_id=f"q-{idx}",
                        agent_id="replay_mm",
                        side=Side.BUY,
                        price=99.99,
                        qty=2,
                        order_type=OrderType.POST_ONLY,
                        ts_sim_ns=fr.ts_sim_ns,
                    )
                )
                gw.submit(
                    Order(
                        client_order_id=f"qa-{idx}",
                        agent_id="replay_mm",
                        side=Side.SELL,
                        price=100.01,
                        qty=2,
                        order_type=OrderType.POST_ONLY,
                        ts_sim_ns=fr.ts_sim_ns,
                    )
                )
            for ev in gw.poll_events():
                if isinstance(ev.payload, Fill):
                    fills.append(ev.payload)
        digest = hash_object([(f.exec_id, f.qty, f.price) for f in fills])
        return len(fills), sum(f.qty for f in fills), digest

    ex_n, ex_sh, ex_h = _run_model(ReplayFillModel.EXACT)
    ex_n2, ex_sh2, ex_h2 = _run_model(ReplayFillModel.EXACT)
    co_n, co_sh, co_h = _run_model(ReplayFillModel.CONSERVATIVE)
    return {
        "frames_count": len(frames),
        "exact_fills": ex_n,
        "exact_shares": ex_sh,
        "exact_digest": ex_h,
        "exact_deterministic": ex_h == ex_h2 and ex_n == ex_n2 and ex_sh == ex_sh2,
        "conservative_fills": co_n,
        "conservative_shares": co_sh,
        "conservative_digest": co_h,
        "conservative_le_exact": co_sh <= ex_sh,
    }


def run_stress_suite(cfg: AegisConfig, *, output_dir: Path) -> dict[str, object]:
    """Execute 3x arrival/volatility stress suite across risky test scenarios."""
    base_d = cfg.model_dump(mode="python")
    stress_names = ("volatile", "high_informed", "ood_stress")
    seeds = list(range(cfg.eval.seeds_test.start, cfg.eval.seeds_test.start + 10))
    tasks: list[tuple[str, dict[str, Any], dict[str, Any], int, int]] = []
    for name in stress_names:
        sc_raw = yaml.safe_load(
            (REPO_ROOT / "configs" / "scenarios" / f"{name}.yaml").read_text(encoding="utf-8")
        )
        sc = ScenarioConfig.model_validate(sc_raw)
        stressed = sc.model_copy(
            update={
                "noise_arrival_rate": sc.noise_arrival_rate * 3.0,
                "base_volatility": min(0.25, sc.base_volatility * 1.5),
                "jump_intensity": sc.jump_intensity * 2.0,
            }
        )
        for s in seeds:
            tasks.append(("A5", stressed.model_dump(mode="python"), base_d, s, 60))

    episodes = execute_parallel_tasks(tasks)
    by_scen: dict[str, list[EpisodeSummary]] = {n: [] for n in stress_names}
    for ep in episodes:
        by_scen[ep.scenario].append(ep)
    groups = [aggregate_episodes("A5_3x_stress", n, by_scen[n]).to_dict() for n in stress_names]
    max_inv = max(e.max_abs_inventory for e in episodes)
    out = {
        "mode": "stress_3x",
        "q_max": cfg.risk.q_max,
        "max_observed_abs_inventory": max_inv,
        "invariant_inv01_ok": max_inv <= cfg.risk.q_max,
        "episodes_run": len(episodes),
        "groups": groups,
    }
    _write_json(output_dir / "stress_summary.json", out)
    return out


def _bootstrap_mean_ci95(values: list[float], *, n_resamples: int = 10_000) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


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

    # Enforce strict test-seed non-contamination
    for s in main_seeds:
        if not eval_cfg.seeds_test.contains(s):
            raise ValueError(f"Evaluation seed {s} outside seeds_test")

    # Measure INV-14 hot-path latency on clean idle system before parallel worker pools
    lat_bench: LatencyBenchResult = run_latency_benchmark(cfg)

    base_d = cfg.model_dump(mode="python")
    # Run paired ablation tasks across A0..A5 first
    ablation_tasks: list[tuple[str, dict[str, Any], dict[str, Any], int, int]] = []
    for variant in ABLATION_VARIANTS:
        for sc in scenarios:
            sc_d = sc.model_dump(mode="python")
            for s in ablation_seeds:
                ablation_tasks.append((variant, sc_d, base_d, s, ep_sec))

    # Run remaining full A5 test seeds beyond ablation_seeds so full has 200 seeds x 8 scenarios
    extra_seeds = [s for s in main_seeds if s not in set(ablation_seeds)]
    extra_tasks: list[tuple[str, dict[str, Any], dict[str, Any], int, int]] = [
        ("A5", sc.model_dump(mode="python"), base_d, s, ep_sec)
        for sc in scenarios
        for s in extra_seeds
    ]

    ablation_episodes = execute_parallel_tasks(ablation_tasks)
    extra_a5_episodes = execute_parallel_tasks(extra_tasks)
    all_a5_episodes = [e for e in ablation_episodes if e.agent == "A5"] + extra_a5_episodes

    # Group summaries per scenario for A5 across all `main_seeds`
    a5_groups: list[GroupSummary] = []
    for sc in scenarios:
        sc_eps = [e for e in all_a5_episodes if e.scenario == sc.name]
        a5_groups.append(aggregate_episodes("A5", sc.name, sc_eps))

    # Overall ablation summaries across scenarios on paired `ablation_seeds`
    ablation_groups: list[GroupSummary] = []
    for variant in ABLATION_VARIANTS:
        v_eps = [e for e in ablation_episodes if e.agent == variant]
        ablation_groups.append(aggregate_episodes(variant, "ALL_PAIRED", v_eps))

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

    # Per-scenario A5 vs 0 95% CI and paired A5 vs A0 per scenario with Holm adjustment
    scen_ci95: list[dict[str, object]] = []
    per_sc_vs_a0_raw: list[tuple[str, float, float, float, float, float, int]] = []
    for sc in scenarios:
        sc_vals = [e.pnl for e in all_a5_episodes if e.scenario == sc.name]
        lo95, hi95 = _bootstrap_mean_ci95(sc_vals)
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
        "toxicity_weights_sha256": _sha256_file(DEFAULT_TOXICITY_WEIGHTS_PATH),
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
    _write_json(output_dir / "env.json", env_meta)
    _write_json(output_dir / "manifest.json", manifest)
    _write_json(output_dir / "results.json", [e.to_dict() for e in all_a5_episodes])
    _write_json(output_dir / "ablation.json", [e.to_dict() for e in ablation_episodes])
    _write_json(output_dir / "league.json", [s.to_dict() for s in league_standings])
    _write_json(output_dir / "submission_numbers.json", submission_numbers)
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
