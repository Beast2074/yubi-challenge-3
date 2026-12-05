"""Typer CLI entrypoint for AEGIS-MM (`warmup`, `run`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numba
import numpy as np
import orjson
import typer

from aegis import __version__
from aegis.agents.aegis_agent import AegisAgent
from aegis.agents.arena_sim import run_world_episode
from aegis.core.clock import SimClock
from aegis.core.config import load_config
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


@numba.njit(cache=True)
def _warmup_kernel(values: np.ndarray) -> float:
    """Representative JIT kernel compiled during Docker build to pre-populate cache."""
    acc = 0.0
    for i in range(values.shape[0]):
        acc += float(values[i]) * 0.5
    return acc


@app.command()
def warmup() -> None:
    """Verify runtime imports and bake Numba JIT compilation into NUMBA_CACHE_DIR."""
    import pydantic
    import structlog
    import yaml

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
) -> None:
    """Run deterministic risk-governed AEGIS-MM episode and write summary artifacts."""
    cfg, cfg_hash = load_config(config, overrides=set_overrides)
    clock = SimClock(start_ns=0)
    rng = RngStreams(cfg.master_seed)

    out_dir = output_dir if output_dir is not None else Path("artifacts") / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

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

    result = {
        "phase": "P6",
        "status": "ok",
        "run_name": cfg.run_name,
        "master_seed": cfg.master_seed,
        "scenario": cfg.scenario.name,
        "episode_seconds": cfg.scenario.episode_seconds,
        "q_max": cfg.risk.q_max,
        "config_hash": cfg_hash,
        "pnl": round(ep.pnl, 6),
        "final_inventory": ep.final_inventory,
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
    (out_dir / "summary.json").write_bytes(
        orjson.dumps(result, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2)
    )
    logger.info(
        "run_completed",
        pnl=result["pnl"],
        fill_count=ep.fill_count,
        final_inventory=ep.final_inventory,
        kill_switch_state=gov_ks.state.value,
        state_hash=ep.state_hash[:12],
    )
    typer.echo(orjson.dumps(result, option=orjson.OPT_SORT_KEYS).decode("utf-8"))


if __name__ == "__main__":
    app()
