"""Typer CLI entrypoint for AEGIS-MM (`warmup`, `run`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numba
import numpy as np
import orjson
import typer

from aegis import __version__
from aegis.core.clock import SimClock
from aegis.core.config import load_config
from aegis.core.hashing import hash_object
from aegis.core.rng import RngStreams
from aegis.obs.logging import configure_logging
from aegis.strategy.features import _imbalance_from_sums, _ring_push_signed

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
    """Validate config, log deterministic metadata, and write P0 run summary."""
    cfg, cfg_hash = load_config(config, overrides=set_overrides)
    clock = SimClock(start_ns=0)
    rng = RngStreams(cfg.master_seed)
    stream = rng.spawn("p0_smoke")
    smoke_draw = float(stream.normal(0.0, 1.0))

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

    result = {
        "phase": "P0",
        "run_name": cfg.run_name,
        "master_seed": cfg.master_seed,
        "scenario": cfg.scenario.name,
        "config_hash": cfg_hash,
        "smoke_draw_hash": hash_object({"smoke_draw": smoke_draw}),
        "status": "scaffold_ready",
    }
    (out_dir / "summary.json").write_bytes(
        orjson.dumps(result, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2)
    )
    typer.echo(orjson.dumps(result, option=orjson.OPT_SORT_KEYS).decode("utf-8"))


if __name__ == "__main__":
    app()
