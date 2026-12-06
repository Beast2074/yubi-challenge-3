"""Typer CLI entrypoint for AEGIS-MM (`warmup`, `run`)."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Annotated, Any

import numba
import numpy as np
import orjson
import typer
import yaml

from aegis import __version__
from aegis.agents.aegis_agent import AegisAgent
from aegis.agents.arena_sim import run_world_episode
from aegis.core.clock import SimClock
from aegis.core.config import AegisConfig, ScenarioConfig, load_config
from aegis.core.hashing import hash_object
from aegis.core.rng import RngStreams
from aegis.obs.logging import configure_logging
from aegis.strategy.features import _imbalance_from_sums, _ring_push_signed
from aegis.toxicity.model import _linear_logit_numba, _sigmoid_scalar

app = typer.Typer(
    name="aegis",
    help="AEGIS-MM: Adversarial Market-Making Agent CLI.",
    no_args_is_help=True,
)
QUICK_SCENARIO_NAMES: tuple[str, ...] = ("calm", "high_informed", "ood_stress")


@numba.njit(cache=True)
def _warmup_kernel(values: np.ndarray) -> float:
    """Representative JIT kernel compiled during Docker build to pre-populate cache."""
    acc = 0.0
    for i in range(values.shape[0]):
        acc += float(values[i]) * 0.5
    return acc


def _run_quick_episode_worker(
    task: tuple[dict[str, Any], dict[str, Any], int, int],
) -> dict[str, Any]:
    cfg_d, sc_d, seed, ep_s = task
    sc = ScenarioConfig.model_validate(sc_d)
    cfg = AegisConfig.model_validate(cfg_d).model_copy(update={"master_seed": seed, "scenario": sc})
    agent = AegisAgent("subject", RngStreams(seed).spawn("subject"), config=cfg)
    ep = run_world_episode(sc, master_seed=seed, subject_agent=agent, episode_seconds=ep_s)
    return {
        "scenario": sc.name,
        "seed": seed,
        "pnl": round(ep.pnl, 6),
        "final_inventory": ep.final_inventory,
        "max_abs_inventory": ep.max_abs_inventory,
        "fill_count": ep.fill_count,
        "mean_markout_1s": round(ep.mean_markout_1s, 6),
        "kill_switch_state": agent.gov_state.kill_switch.state.value,
        "journal_hash": ep.journal_hash,
        "state_hash": ep.state_hash,
    }


def _run_single_episode(
    cfg: AegisConfig,
    cfg_hash: str,
    out_dir: Path,
    logger: Any,
) -> dict[str, Any]:
    rng = RngStreams(cfg.master_seed)
    agent = AegisAgent("subject", rng.spawn("subject"), config=cfg)
    ep = run_world_episode(
        cfg.scenario,
        master_seed=cfg.master_seed,
        subject_agent=agent,
        episode_seconds=cfg.scenario.episode_seconds,
    )
    gov_ks = agent.gov_state.kill_switch
    tox = agent.policy.toxicity
    adapt = agent.last_adaptation

    result: dict[str, Any] = {
        "phase": "P6",
        "status": "ok",
        "run_name": cfg.run_name,
        "episodes_count": 1,
        "master_seed": cfg.master_seed,
        "scenario": cfg.scenario.name,
        "episode_seconds": cfg.scenario.episode_seconds,
        "q_max": cfg.risk.q_max,
        "config_hash": cfg_hash,
        "pnl": round(ep.pnl, 6),
        "final_inventory": ep.final_inventory,
        "max_abs_inventory": ep.max_abs_inventory,
        "final_cash": round(ep.final_cash, 6),
        "final_mid": round(ep.final_mid, 6),
        "fill_count": ep.fill_count,
        "cancels_requested": agent.fsm.total_cancels_requested,
        "max_drawdown_pct": round(gov_ks.drawdown_pct, 6),
        "kill_switch_state": gov_ks.state.value,
        "tox_tier": (agent.last_decision.tox_tier if agent.last_decision is not None else "OFF"),
        "tox_matured_count": tox.matured_count if tox is not None else 0,
        "tox_ece": round(tox.last_ece, 6) if tox is not None else 0.0,
        "adapt_arm_id": adapt.arm.arm_id if adapt is not None else 2,
        "adapt_regime": adapt.regime if adapt is not None else "NORMAL",
        "adapt_spread_mult": round(adapt.spread_mult, 4) if adapt is not None else 1.0,
        "adapt_uptime": round(adapt.rolling_uptime, 4) if adapt is not None else 1.0,
        "adapt_cusum_resets": adapt.cusum_resets if adapt is not None else 0,
        "mean_markout_200ms": round(ep.mean_markout_200ms, 6),
        "mean_markout_1s": round(ep.mean_markout_1s, 6),
        "mean_markout_5s": round(ep.mean_markout_5s, 6),
        "decisions_count": agent.decisions_count,
        "journal_hash": ep.journal_hash,
        "state_hash": ep.state_hash,
        "run_digest": hash_object(
            {
                "config_hash": cfg_hash,
                "journal_hash": ep.journal_hash,
                "state_hash": ep.state_hash,
                "pnl": round(ep.pnl, 6),
            }
        ),
    }
    logger.info(
        "run_completed",
        pnl=result["pnl"],
        fill_count=ep.fill_count,
        final_inventory=ep.final_inventory,
        kill_switch_state=gov_ks.state.value,
        state_hash=ep.state_hash[:12],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_bytes(
        orjson.dumps(result, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2)
    )
    return result


def _run_quick_batch(
    cfg: AegisConfig,
    cfg_hash: str,
    config_path: Path,
    out_dir: Path,
    logger: Any,
) -> dict[str, Any]:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    scen_dir = config_path.resolve().parent / "scenarios"
    n_sc = min(cfg.eval.quick_scenarios, len(QUICK_SCENARIO_NAMES))
    n_seeds = cfg.eval.quick_seeds
    ep_s = cfg.eval.quick_episode_seconds
    scenarios = [
        ScenarioConfig.model_validate(
            yaml.safe_load((scen_dir / f"{name}.yaml").read_text(encoding="utf-8"))
        )
        for name in QUICK_SCENARIO_NAMES[:n_sc]
    ]
    seeds = [cfg.eval.seeds_test.start + i for i in range(n_seeds)]
    cfg_d = cfg.model_dump(mode="python")
    tasks = [(cfg_d, sc.model_dump(mode="python"), s, ep_s) for sc in scenarios for s in seeds]
    cpu_quota = os.cpu_count() or 2
    cgroup_max = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_max.is_file():
        parts = cgroup_max.read_text(encoding="utf-8").strip().split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
            cpu_quota = max(1, round(int(parts[0]) / int(parts[1])))
    workers = max(1, min(4, cpu_quota, len(tasks)))
    if workers <= 1:
        episodes = [_run_quick_episode_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            episodes = list(pool.map(_run_quick_episode_worker, tasks, chunksize=2))

    per_scen: dict[str, dict[str, Any]] = {}
    for sc in scenarios:
        rows = [e for e in episodes if e["scenario"] == sc.name]
        per_scen[sc.name] = {
            "n_seeds": len(rows),
            "mean_pnl": round(float(np.mean([r["pnl"] for r in rows])), 4),
            "total_fills": sum(int(r["fill_count"]) for r in rows),
            "max_abs_inventory": max(int(r["max_abs_inventory"]) for r in rows),
            "mean_markout_1s": round(float(np.mean([r["mean_markout_1s"] for r in rows])), 6),
        }

    journal_hash = hash_object([e["journal_hash"] for e in episodes])
    state_hash = hash_object([e["state_hash"] for e in episodes])
    mean_pnl = round(float(np.mean([e["pnl"] for e in episodes])), 6)
    total_fills = sum(int(e["fill_count"]) for e in episodes)
    max_abs_inv = max(int(e["max_abs_inventory"]) for e in episodes)
    mean_mo_1s = round(float(np.mean([e["mean_markout_1s"] for e in episodes])), 6)
    result: dict[str, Any] = {
        "phase": "P11",
        "status": "ok",
        "run_name": cfg.run_name,
        "episodes_count": len(episodes),
        "n_seeds": n_seeds,
        "n_scenarios": n_sc,
        "scenarios": [sc.name for sc in scenarios],
        "episode_seconds": ep_s,
        "q_max": cfg.risk.q_max,
        "config_hash": cfg_hash,
        "pnl": mean_pnl,
        "final_inventory": int(episodes[-1]["final_inventory"]),
        "max_abs_inventory": max_abs_inv,
        "fill_count": total_fills,
        "mean_markout_1s": mean_mo_1s,
        "kill_switch_state": (
            "HALT" if any(e["kill_switch_state"] == "HALT" for e in episodes) else "NORMAL"
        ),
        "per_scenario": per_scen,
        "journal_hash": journal_hash,
        "state_hash": state_hash,
        "run_digest": hash_object(
            {
                "config_hash": cfg_hash,
                "journal_hash": journal_hash,
                "state_hash": state_hash,
                "pnl": mean_pnl,
            }
        ),
    }
    logger.info(
        "run_completed",
        episodes_count=len(episodes),
        pnl=mean_pnl,
        fill_count=total_fills,
        max_abs_inventory=max_abs_inv,
        state_hash=state_hash[:12],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_bytes(
        orjson.dumps(result, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2)
    )
    return result


@app.command()
def warmup() -> None:
    """Verify runtime imports and bake Numba JIT compilation into NUMBA_CACHE_DIR."""
    import pydantic
    import structlog

    sample = np.ones(16, dtype=np.float64)
    result = _warmup_kernel(sample)
    ring_buf = np.zeros(8, dtype=np.float64)
    _ring_push_signed(ring_buf, 0, 0, 0.0, 0.0, 1.0)
    _imbalance_from_sums(1.0, 2.0)
    _sigmoid_scalar(0.0)
    _linear_logit_numba(sample, sample, sample, sample, 0.0)
    summary = {
        "aegis_version": __version__,
        "numpy": np.__version__,
        "numba": numba.__version__,
        "pydantic": pydantic.__version__,
        "yaml": yaml.__version__,
        "structlog": structlog.__version__,
        "warmup_check": result,
    }
    typer.echo(orjson.dumps(summary, option=orjson.OPT_SORT_KEYS).decode("utf-8"))


@app.command()
def run(
    config: Annotated[
        Path,
        typer.Option("--config", help="Path to YAML run configuration."),
    ] = Path("configs/quick.yaml"),
    set_overrides: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override config value as key.path=value."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Artifact output directory."),
    ] = None,
    single: Annotated[
        bool,
        typer.Option("--single", help="Run a single configured episode instead of quick batch."),
    ] = False,
) -> None:
    """Run deterministic risk-governed AEGIS-MM quick suite or configured single episode."""
    cfg, cfg_hash = load_config(config, overrides=set_overrides)
    clock = SimClock(start_ns=0)
    out_dir = output_dir if output_dir is not None else Path("artifacts") / cfg.run_name
    logger = configure_logging(
        clock=clock,
        run_id=cfg.run_name,
        seed=cfg.master_seed,
        component="cli",
    )
    logger.info(
        "run_initialized",
        config_hash=cfg_hash,
        scenario=cfg.scenario.name,
        q_max=cfg.risk.q_max,
    )
    if single or set_overrides:
        result = _run_single_episode(cfg, cfg_hash, out_dir, logger)
    else:
        result = _run_quick_batch(cfg, cfg_hash, config, out_dir, logger)
    typer.echo(orjson.dumps(result, option=orjson.OPT_SORT_KEYS).decode("utf-8"))


if __name__ == "__main__":
    app()
