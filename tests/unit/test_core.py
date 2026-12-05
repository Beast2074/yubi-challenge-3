"""Unit tests for P0 core primitives: clock, RNG, hashing, config, logging, and CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from aegis.cli import app
from aegis.core.clock import SimClock, WallClock
from aegis.core.config import load_config
from aegis.core.hashing import GENESIS_HASH, canonical_json_bytes, chain_hash, hash_object
from aegis.core.rng import RngStreams
from aegis.obs.logging import configure_logging

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_sim_clock_monotonicity() -> None:
    """SimClock advances monotonically and rejects backward timestamps."""
    clock = SimClock(start_ns=100)
    assert clock.now_ns() == 100
    assert clock.advance_to(250) == 250
    assert clock.advance_by(50) == 300

    with pytest.raises(ValueError, match="backward"):
        clock.advance_to(299)
    with pytest.raises(ValueError, match="delta_ns"):
        clock.advance_by(-1)


def test_wall_clock_returns_positive_ns() -> None:
    """WallClock returns positive nanosecond epoch timestamps."""
    assert WallClock().now_ns() > 0


def test_rng_streams_determinism_and_order_independence() -> None:
    """Streams spawned from the same seed and label match regardless of spawn order."""
    rng_a = RngStreams(42)
    rng_b = RngStreams(42)

    s_a_noise = rng_a.spawn("noise")
    s_a_inf = rng_a.spawn("informed")

    # Reverse order in rng_b
    s_b_inf = rng_b.spawn("informed")
    s_b_noise = rng_b.spawn("noise")

    assert np.array_equal(s_a_noise.normal(size=10), s_b_noise.normal(size=10))
    assert np.array_equal(s_a_inf.normal(size=10), s_b_inf.normal(size=10))

    with pytest.raises(ValueError, match="already spawned"):
        rng_a.spawn("noise")

    many = rng_a.spawn_many("batch", 3)
    assert len(many) == 3


def test_hashing_canonical_and_chain() -> None:
    """Canonical hashing is dict-key-order invariant and chain_hash tracks history."""
    h1 = hash_object({"b": 2, "a": 1})
    h2 = hash_object({"a": 1, "b": 2})
    assert h1 == h2
    assert canonical_json_bytes({"b": 2, "a": 1}) == b'{"a":1,"b":2}'

    c1 = chain_hash(GENESIS_HASH, {"seq": 1})
    c2 = chain_hash(c1, {"seq": 2})
    assert c1 != GENESIS_HASH
    assert c2 != c1


def test_config_load_and_live_overrides() -> None:
    """load_config supports --set overrides and rejects unknown keys."""
    cfg_base, hash_base = load_config(REPO_ROOT / "configs" / "quick.yaml")
    assert cfg_base.risk.q_max == 50
    assert cfg_base.scenario.tick_size == pytest.approx(0.01)

    cfg_mod, hash_mod = load_config(
        REPO_ROOT / "configs" / "quick.yaml",
        overrides=["risk.q_max=25", "scenario.tick_size=0.05"],
    )
    assert cfg_mod.risk.q_max == 25
    assert cfg_mod.scenario.tick_size == pytest.approx(0.05)
    assert hash_mod != hash_base

    with pytest.raises(ValidationError):
        load_config(REPO_ROOT / "configs" / "quick.yaml", overrides=["risk.nonexistent=1"])

    with pytest.raises(ValueError, match="key.path=value"):
        load_config(REPO_ROOT / "configs" / "quick.yaml", overrides=["invalid_override"])


def test_structured_logging_fields() -> None:
    """Structured JSON logs enforce required fields and gate ts_wall on live_mode."""
    clock = SimClock(start_ns=123_456)
    sim_buf = io.StringIO()
    sim_log = configure_logging(
        clock=clock,
        run_id="r1",
        seed=2000,
        component="unit_test",
        live_mode=False,
        stream=sim_buf,
    )
    sim_log.info("quote_sent", depth=2)
    sim_rec = json.loads(sim_buf.getvalue().strip())
    assert sim_rec["ts_sim_ns"] == 123_456
    assert sim_rec["run_id"] == "r1"
    assert sim_rec["seed"] == 2000
    assert sim_rec["component"] == "unit_test"
    assert sim_rec["level"] == "info"
    assert sim_rec["event"] == "quote_sent"
    assert "ts_wall" not in sim_rec

    live_buf = io.StringIO()
    live_log = configure_logging(
        clock=clock,
        run_id="r1",
        seed=2000,
        component="unit_test",
        live_mode=True,
        stream=live_buf,
    )
    live_log.info("heartbeat")
    live_rec = json.loads(live_buf.getvalue().strip())
    assert isinstance(live_rec["ts_wall"], int)


def test_cli_warmup_and_run(tmp_path: Path) -> None:
    """Typer CLI warmup and run commands execute deterministically."""
    runner = CliRunner()
    res_warmup = runner.invoke(app, ["warmup"])
    assert res_warmup.exit_code == 0, res_warmup.output
    warmup_payload = json.loads(res_warmup.output.strip())
    assert warmup_payload["warmup_check"] == pytest.approx(8.0)

    out_dir = tmp_path / "quick_out"
    res_run = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(REPO_ROOT / "configs" / "quick.yaml"),
            "--set",
            "risk.q_max=20",
            "--set",
            "scenario.episode_seconds=30",
            "--output-dir",
            str(out_dir),
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "ok"
    assert summary["q_max"] == 20
    assert abs(summary["final_inventory"]) <= 20
    assert summary["fill_count"] > 0
