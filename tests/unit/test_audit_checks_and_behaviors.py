"""Meaningful edge-case behavioral tests and negative fail-proofs across V01-V20 gates."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import orjson
import pytest
from typer.testing import CliRunner

from aegis.cli import app
from aegis.core.types import Order, OrderType, Side
from aegis.eval.runner import load_all_scenarios, load_base_config
from aegis.eval.tox_eval import evaluate_toxicity_splits, roc_auc_numpy
from aegis.exchange.engine import Arena
from aegis.gateway.faults import FaultConfig, FaultInjectingGateway
from aegis.gateway.sim_gateway import SimGateway
from aegis.strategy.quoting import glft_offsets
from aegis.tools import cleanup_audit, finalize
from aegis.tools.verify_checks import (
    _validate_dockerfile,
    _validate_exact_pins,
    _validate_hashed_lock,
)
from aegis.world.flow import HawkesProcess, generate_poisson_arrivals_ns

ROOT = Path(__file__).resolve().parents[2]


def test_fault_injecting_gateway_edge_paths_and_disconnect_windows() -> None:
    cfg = load_base_config()
    arena = Arena(cfg.scenario, master_seed=77)
    arena.register_agent("mm")
    inner = SimGateway(arena, "mm")
    f_cfg = FaultConfig(
        packet_drop_prob=0.0,
        disconnect_windows_ns=((100, 500),),
        stale_feed_windows_ns=((100, 500),),
    )
    gw = FaultInjectingGateway(inner, np.random.default_rng(7), f_cfg)

    o_dis = Order("o1", "mm", Side.BUY, 100.0, 1, OrderType.POST_ONLY, 200)
    assert gw.is_connected(200) is False
    assert gw.submit(o_dis) is False
    assert gw.cancel("o1", 200) is False
    assert gw.replace("o1", o_dis) is False
    assert gw.cancel_all(200) == 0
    assert gw.injected_drops == 3

    # Active drop probability rejects submits/cancels/replaces deterministically
    drop_gw = FaultInjectingGateway(
        inner, np.random.default_rng(7), FaultConfig(packet_drop_prob=1.0)
    )
    o_ok = Order("o2", "mm", Side.BUY, 100.0, 1, OrderType.POST_ONLY, 600)
    assert drop_gw.submit(o_ok) is False
    assert drop_gw.cancel("o2", 600) is False
    assert drop_gw.replace("o2", o_ok) is False
    assert drop_gw.injected_drops == 3


def test_flow_and_quoting_validation_bounds() -> None:
    rng = np.random.default_rng(1)
    assert len(generate_poisson_arrivals_ns(0.0, 1_000_000, rng)) == 0
    with pytest.raises(ValueError, match="rate_per_sec"):
        generate_poisson_arrivals_ns(-1.0, 1_000_000, rng)

    with pytest.raises(ValueError, match="mu"):
        HawkesProcess(mu=-0.1, alpha=1.0, beta=2.0)
    with pytest.raises(ValueError, match="alpha < beta"):
        HawkesProcess(mu=1.0, alpha=2.5, beta=2.0)
    hp_zero = HawkesProcess(mu=0.0, alpha=0.5, beta=2.0)
    assert len(hp_zero.simulate_ns(1_000_000, rng)) == 0

    with pytest.raises(ValueError):
        glft_offsets(inventory=0, sigma=-0.01, gamma=0.1, a_bid=2.0, k_bid=20.0)


def test_roc_auc_and_tox_eval_splits() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    assert roc_auc_numpy(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc_numpy(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert roc_auc_numpy(np.array([1, 1]), np.array([0.5, 0.5])) == 0.5

    cfg = load_base_config()
    scs = [s for s in load_all_scenarios() if s.name in ("calm", "ood_stress")]
    res = evaluate_toxicity_splits(cfg, scs, seeds=[2000, 2001], episode_seconds=10)
    assert 0.0 <= float(res["test_id_auc"]) <= 1.0  # type: ignore[arg-type]
    assert 0.0 <= float(res["test_ood_auc"]) <= 1.0  # type: ignore[arg-type]


def test_pinning_validators_reject_tampered_inputs(tmp_path: Path) -> None:
    assert _validate_exact_pins(["numpy>=2.0"], "project")
    assert _validate_exact_pins(["websockets==13.0"], "project")

    bad_lock = tmp_path / "requirements.lock"
    bad_lock.write_text("scipy==1.18.1\n", encoding="utf-8")
    errs = _validate_hashed_lock(bad_lock)
    assert any("missing --hash" in e or "not allowed" in e for e in errs)

    bad_df = tmp_path / "Dockerfile"
    bad_df.write_text("FROM python:latest\nRUN pip install numpy\n", encoding="utf-8")
    df_errs = _validate_dockerfile(bad_df)
    assert len(df_errs) >= 2


def test_cleanup_audit_detects_duplicates_and_orphans(tmp_path: Path) -> None:
    (tmp_path / "src" / "aegis").mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    (tmp_path / "src" / "aegis" / "a.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "src" / "aegis" / "b.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "configs" / "orphan_unused.yaml").write_text("foo: bar\n", encoding="utf-8")
    assert len(cleanup_audit._find_duplicate_files(tmp_path)) == 1
    assert "configs/orphan_unused.yaml" in cleanup_audit._find_orphan_configs(tmp_path)


def test_finalize_full_git_c1_c2_and_tag_workflow(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git binary unavailable in slim container")
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@local.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "artifacts" / "full").mkdir(parents=True)
    (tmp_path / "configs" / "agents").mkdir(parents=True)
    for rel in (
        "SUBMISSION.md",
        "artifacts/full/submission_numbers.json",
        "artifacts/full/manifest.json",
        "configs/agents/toxicity_weights.json",
        "configs/risk.yaml",
    ):
        (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())
    if (ROOT / "artifacts" / "coverage.json").is_file():
        (tmp_path / "artifacts" / "coverage.json").write_bytes(
            (ROOT / "artifacts" / "coverage.json").read_bytes()
        )
    if (ROOT / "dashboard" / "data" / "summary.json").is_file():
        (tmp_path / "dashboard" / "data").mkdir(parents=True, exist_ok=True)
        (tmp_path / "dashboard" / "data" / "summary.json").write_bytes(
            (ROOT / "dashboard" / "data" / "summary.json").read_bytes()
        )

    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "C1"], cwd=tmp_path, check=True, capture_output=True)

    # Dirty tree must fail before finalizing
    (tmp_path / "dirty.txt").write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError, match="clean"):
        finalize.finalize_submission(
            root=tmp_path,
            name="Ada",
            college="IIT",
            roll="1",
            repo_url="https://example.com",
            ai_summary="Three bugs verified cleanly via invariant checks and clean-room Docker.",
            commit_tag=True,
        )
    (tmp_path / "dirty.txt").unlink()

    out = finalize.finalize_submission(
        root=tmp_path,
        name="Ada Lovelace",
        college="IIT Madras",
        roll="CS22B001",
        repo_url="https://github.com/example/aegis",
        ai_summary="Three bugs caught and fixed cleanly with property and clean-room guards.",
        commit_tag=True,
    )
    assert out["status"] == "ok"
    assert out["c1_freeze_sha"] != out["c2_final_sha"]
    tags = subprocess.check_output(["git", "tag"], cwd=tmp_path, text=True).splitlines()
    assert "submission" in tags


def test_finalize_workflow_without_git_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "artifacts" / "full").mkdir(parents=True)
    (tmp_path / "configs" / "agents").mkdir(parents=True)
    for rel in (
        "SUBMISSION.md",
        "artifacts/full/submission_numbers.json",
        "artifacts/full/manifest.json",
        "configs/agents/toxicity_weights.json",
        "configs/risk.yaml",
    ):
        (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())
    if (ROOT / "artifacts" / "coverage.json").is_file():
        (tmp_path / "artifacts" / "coverage.json").write_bytes(
            (ROOT / "artifacts" / "coverage.json").read_bytes()
        )
    if (ROOT / "dashboard" / "data" / "summary.json").is_file():
        (tmp_path / "dashboard" / "data").mkdir(parents=True, exist_ok=True)
        (tmp_path / "dashboard" / "data" / "summary.json").write_bytes(
            (ROOT / "dashboard" / "data" / "summary.json").read_bytes()
        )

    state = {"dirty": True}

    def fake_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        cmd = args[0]
        if cmd == "status":
            return subprocess.CompletedProcess(
                args, 0, "M dirty.txt\n" if state["dirty"] else "", ""
            )
        if cmd == "rev-parse":
            sha = "2" * 12 if state.get("committed") else "1" * 12
            return subprocess.CompletedProcess(args, 0, sha + "\n", "")
        if cmd == "commit":
            state["committed"] = True
            return subprocess.CompletedProcess(args, 0, "", "")
        if cmd == "diff":
            return subprocess.CompletedProcess(args, 0, "SUBMISSION.md\n", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    with monkeypatch.context() as m:
        m.setattr(finalize, "_git", fake_git)
        with pytest.raises(RuntimeError, match="clean"):
            finalize.finalize_submission(
                root=tmp_path,
                name="Ada",
                college="IIT",
                roll="1",
                repo_url="https://example.com",
                ai_summary="Three bugs fixed.",
                commit_tag=True,
            )
        state["dirty"] = False
        out = finalize.finalize_submission(
            root=tmp_path,
            name="Ada Lovelace",
            college="IIT Madras",
            roll="CS22B001",
            repo_url="https://github.com/example/aegis",
            ai_summary="Three bugs caught and fixed cleanly with property and clean-room guards.",
            commit_tag=True,
        )
        assert out["status"] == "ok"
        assert out["c1_freeze_sha"] != out["c2_final_sha"]


def test_cli_single_mode_output(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(ROOT / "configs" / "quick.yaml"),
            "--single",
            "--set",
            "scenario.episode_seconds=5",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert res.exit_code == 0, res.output
    data = orjson.loads((tmp_path / "summary.json").read_bytes())
    assert data["episodes_count"] == 1
    assert data["status"] == "ok"
