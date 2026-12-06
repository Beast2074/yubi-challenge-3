"""Dashboard JSON summary builder (`dashboard/data/summary.json`) from verified artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import orjson

ROOT = Path(__file__).resolve().parents[3]


def load_json_dict(path: Path) -> dict[str, Any]:
    """Load required JSON object cleanly."""
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact missing: {path}")
    data = orjson.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def extract_summary_distributions(results_path: Path) -> dict[str, dict[str, list[float]]]:
    """Extract compact per-scenario distribution arrays for A5 test episodes."""
    if not results_path.is_file():
        return {}
    raw = orjson.loads(results_path.read_bytes())
    rows = (
        raw if isinstance(raw, list) else (raw.get("main_a5", []) if isinstance(raw, dict) else [])
    )
    by_scen: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        scen = str(row["scenario"])
        bucket = by_scen.setdefault(
            scen, {"pnl": [], "markout_1s": [], "max_drawdown_pct": [], "uptime_pct": []}
        )
        bucket["pnl"].append(round(float(row["pnl"]), 4))
        bucket["markout_1s"].append(round(float(row["mean_markout_1s"]), 6))
        bucket["max_drawdown_pct"].append(round(float(row["max_drawdown_pct"]), 5))
        up_raw = float(row.get("uptime_pct", row.get("uptime_fraction", 1.0) * 100.0))
        bucket["uptime_pct"].append(round(up_raw, 2))
    return by_scen


def build_dashboard_summary(root: Path = ROOT) -> dict[str, Any]:
    """Assemble `dashboard/data/summary.json` exclusively from verified artifacts."""
    full_dir = root / "artifacts" / "full"
    sub = load_json_dict(full_dir / "submission_numbers.json")
    manifest = load_json_dict(full_dir / "manifest.json")
    env = load_json_dict(full_dir / "env.json")
    weights_path = root / "configs" / "agents" / "toxicity_weights.json"
    weights = load_json_dict(weights_path)
    weights_sha = hashlib.sha256(weights_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    a5_rows: list[dict[str, Any]] = list(sub["a5_by_scenario"])
    pnls = np.array([float(r["mean_pnl"]) for r in a5_rows], dtype=np.float64)
    sharpes = np.array([float(r["cross_seed_sharpe"]) for r in a5_rows], dtype=np.float64)
    dd_worst = max(float(r["worst_max_dd_pct"]) for r in a5_rows)
    max_inv = max(int(r["max_abs_inv"]) for r in a5_rows)
    total_fills = sum(int(r["total_fills"]) for r in a5_rows)

    ablation_overall: list[dict[str, Any]] = list(sub["ablation_overall"])
    a5_paired = next((r for r in ablation_overall if r["agent"] == "A5"), ablation_overall[-1])

    cov_info: dict[str, Any] = {}
    cov_path = root / "artifacts" / "coverage.json"
    if cov_path.is_file():
        cov_raw = orjson.loads(cov_path.read_bytes()).get("totals", {})
        cov_info = {
            "combined_line_branch_pct": round(float(cov_raw.get("percent_covered", 0.0)), 2),
            "branch_only_pct": round(float(cov_raw.get("percent_branches_covered", 0.0)), 2),
        }

    return {
        "meta": {
            "mode": str(sub["mode"]),
            "n_test_seeds": int(sub["n_test_seeds"]),
            "n_scenarios": int(sub["n_scenarios"]),
            "episode_seconds": int(sub["episode_seconds"]),
            "total_a5_episodes": int(manifest["total_a5_episodes"]),
            "total_ablation_episodes": int(manifest["total_ablation_episodes"]),
            "seed_range": list(manifest["seed_range"]),
            "env": env,
            "toxicity_weights_sha256": weights_sha,
            "coverage": cov_info,
        },
        "kpis": {
            "total_a5_episodes": int(manifest["total_a5_episodes"]),
            "total_a5_fills": total_fills,
            "mean_scenario_pnl": round(float(np.mean(pnls)), 2),
            "mean_scenario_sharpe": round(float(np.mean(sharpes)), 4),
            "a5_paired_sharpe": float(a5_paired["cross_seed_sharpe"]),
            "a5_paired_median_pnl": float(a5_paired["median_pnl"]),
            "a5_paired_markout_1s": float(a5_paired["mean_markout_1s"]),
            "a5_paired_worst_dd_pct": float(a5_paired["worst_max_dd_pct"]),
            "a5_global_worst_dd_pct": round(dd_worst, 4),
            "max_observed_abs_inv": max_inv,
            "policy_step_p99_us": float(sub["latency_bench"]["policy_step_p99_us"]),
            "arena_full_events_per_s": float(sub["latency_bench"]["arena_full_events_per_s"]),
        },
        "a5_by_scenario": a5_rows,
        "scenario_ci_95": list(sub.get("scenario_ci_95", [])),
        "per_scenario_a5_vs_a0": list(sub.get("per_scenario_a5_vs_a0", [])),
        "ablation_overall": ablation_overall,
        "ablation_paired_stats": list(sub["ablation_paired_stats"]),
        "league_standings": list(sub["league_standings"]),
        "latency_bench": dict(sub["latency_bench"]),
        "replay_audit": dict(sub["replay_audit"]),
        "stress_summary": dict(sub["stress_summary"]),
        "toxicity_eval": dict(sub.get("toxicity_eval", {})),
        "toxicity_model": {
            "version": str(weights.get("version", "tier1")),
            "train_auc_tier1": round(float(weights["train_auc_tier1"]), 4),
            "train_auc_tier2": round(float(weights["train_auc_tier2"]), 4),
            "val_ece_after": round(float(weights["val_ece_after"]), 4),
            "iso_x": [round(float(x), 5) for x in weights["iso_x"]],
            "iso_y": [round(float(y), 5) for y in weights["iso_y"]],
        },
        "scenario_distributions": extract_summary_distributions(full_dir / "results.json"),
    }
