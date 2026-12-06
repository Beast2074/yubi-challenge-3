"""Negative fail-proofs for every gate V01-V20 plus SimGateway/runner/CLI coverage."""

from __future__ import annotations

import dataclasses
import datetime as dt
import shutil
import subprocess
from pathlib import Path

import orjson
import pytest
from typer.testing import CliRunner

import aegis.tools.verify as verify_mod
import aegis.tools.verify_checks as vc
import aegis.tools.verify_gates as vg
from aegis import cli
from aegis.core.clock import SimClock
from aegis.core.config import load_config
from aegis.core.types import Order, OrderType, Side
from aegis.eval import runner as eval_runner
from aegis.exchange.engine import Arena
from aegis.gateway.sim_gateway import SimGateway
from aegis.obs.logging import configure_logging
from aegis.tools.cleanup_audit import run_cleanup_audit

ROOT = Path(__file__).resolve().parents[2]


def test_every_check_v01_to_v20_fails_on_broken_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove every implemented verification gate V01..V20 (V18=N/A) catches broken inputs."""
    # V01: unexpected root file outside allowlist
    r01 = tmp_path / "v01"
    r01.mkdir()
    for d in ("src", "tests"):
        (r01 / d).mkdir()
    for f in ("README.md", "SUBMISSION.md", "Dockerfile", "extra_forbidden.txt"):
        (r01 / f).write_text("x", encoding="utf-8")
    (r01 / ".gitattributes").write_text("* text=auto eol=lf\n", encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(vc, "ROOT", r01)
        assert vc.check_v01_layout().status == "FAIL"

    # V02: missing/over-limit/unfilled SUBMISSION.md
    r02 = tmp_path / "v02"
    r02.mkdir()
    assert vg.check_v02_submission_md(r02).status == "FAIL"
    (r02 / "SUBMISSION.md").write_text("word " * 805, encoding="utf-8")
    assert vg.check_v02_submission_md(r02).status == "FAIL"

    # V03: missing pyproject / unpinned dep / bad lock
    r03 = tmp_path / "v03"
    r03.mkdir()
    (r03 / "pyproject.toml").write_text(
        '[project]\nrequires-python=">=3.12"\ndependencies=["numpy>=2.0"]\n', encoding="utf-8"
    )
    with monkeypatch.context() as m:
        m.setattr(vc, "ROOT", r03)
        assert vc.check_v03_pinning().status == "FAIL"

    # V04: missing docker CLI fails when not inside container
    with monkeypatch.context() as m:
        m.setattr(vg.shutil, "which", lambda _cmd: None)
        if not Path("/.dockerenv").exists():
            assert vg.check_v04_clean_docker_build(ROOT).status == "FAIL"

    # V05: CLI run error causes FAIL
    with monkeypatch.context() as m:
        m.setattr(vc.shutil, "which", lambda _cmd: "docker")
        m.setattr(
            vc,
            "run_cmd",
            lambda _cmd, cwd=ROOT: subprocess.CompletedProcess([], 1, "", "boom"),
        )
        assert vc.check_v05_one_command_run().status == "FAIL"

    # V06: mismatched replay hash causes V06 FAIL cleanly
    import aegis.exchange.journal as j_mod

    orig_replay = j_mod.replay_journal
    with monkeypatch.context() as m:
        m.setattr(
            j_mod,
            "replay_journal",
            lambda *args, **kwargs: dataclasses.replace(
                orig_replay(*args, **kwargs), journal_hash="bad", state_hash="bad"
            ),
        )
        assert vc.check_v06_determinism().status == "FAIL"

    # V07: coverage < 85% causes FAIL
    r07 = tmp_path / "v07"
    (r07 / "artifacts").mkdir(parents=True)
    (r07 / "artifacts" / "coverage.json").write_bytes(
        orjson.dumps({"totals": {"percent_covered": 84.5}})
    )
    with monkeypatch.context() as m:
        m.setattr(vc, "ROOT", r07)
        m.setattr(
            vc,
            "run_cmd",
            lambda _cmd, cwd=ROOT: subprocess.CompletedProcess([], 0, "", ""),
        )
        v07_fail = vc.check_v07_tests_and_coverage()
        assert v07_fail.status == "FAIL"
        assert "< 85.0%" in v07_fail.evidence

    # V08: failing ruff/mypy returns FAIL
    with monkeypatch.context() as m:
        m.setattr(
            vc,
            "run_cmd",
            lambda _cmd, cwd=ROOT: subprocess.CompletedProcess([], 1, "E501 bad line", ""),
        )
        assert vc.check_v08_lint_types().status == "FAIL"

    # V09: missing invariant markers fails
    r09 = tmp_path / "v09"
    (r09 / "tests").mkdir(parents=True)
    (r09 / "tests" / "test_x.py").write_text("def test_noop(): pass\n", encoding="utf-8")
    assert vg.check_v09_invariant_coverage(r09).status == "FAIL"

    # V10: stress breach triggers FAIL
    r10 = tmp_path / "v10"
    (r10 / "artifacts" / "full").mkdir(parents=True)
    (r10 / "artifacts" / "full" / "stress_summary.json").write_bytes(
        orjson.dumps({"invariant_inv01_ok": False, "episodes_run": 30})
    )
    with monkeypatch.context() as m:
        m.setattr(vc, "ROOT", r10)
        assert vc.check_v10_stress_adversarial().status == "FAIL"

    # V11: forbidden runtime import + print triggers FAIL
    r11 = tmp_path / "v11"
    for d in ("core", "strategy", "risk", "oms", "gateway", "exchange", "world", "toxicity"):
        (r11 / "src" / "aegis" / d).mkdir(parents=True)
    (r11 / "src" / "aegis" / "toxicity" / "model.py").write_text("x = 1\n", encoding="utf-8")
    (r11 / "src" / "aegis" / "toxicity" / "trainer.py").write_text("x = 1\n", encoding="utf-8")
    (r11 / "src" / "aegis" / "strategy" / "leak.py").write_text(
        "import scipy\nprint(1)\n", encoding="utf-8"
    )
    assert vg.check_v11_no_hardcoding_leakage(r11).status == "FAIL"

    # V12: stale code_config_sha256 fails
    r12 = tmp_path / "v12"
    shutil.copytree(ROOT / "artifacts" / "full", r12 / "artifacts" / "full")
    man_p = r12 / "artifacts" / "full" / "manifest.json"
    man = orjson.loads(man_p.read_bytes())
    man["code_config_sha256"] = "0" * 64
    man_p.write_bytes(orjson.dumps(man))
    with monkeypatch.context() as m:
        m.setattr(vc, "ROOT", r12)
        assert vc.check_v12_artifact_provenance().status == "FAIL"

    # V13: synthetic API key fails
    r13 = tmp_path / "v13"
    r13.mkdir()
    (r13 / "secret.py").write_text('KEY = "sk-' + "A" * 24 + '"\n', encoding="utf-8")
    assert vg.check_v13_secrets_and_size(r13).status == "FAIL"

    # V14: orphan config & duplicate fails
    r14 = tmp_path / "v14"
    (r14 / "src" / "aegis").mkdir(parents=True)
    (r14 / "configs").mkdir()
    (r14 / "configs" / "unused.yaml").write_text("a: 1\n", encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(verify_mod, "ROOT", r14)
        assert verify_mod.check_v14_hygiene_audit().status == "FAIL"
    assert not run_cleanup_audit(r14).ok

    # V15: past-deadline fails
    with monkeypatch.context() as m:
        m.setattr(
            vg,
            "DEADLINE_DT",
            dt.datetime(2020, 1, 1, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30))),
        )
        assert vg.check_v15_git_and_deadline(ROOT).status == "FAIL"

    # V16: failing README command fails
    r16 = tmp_path / "v16"
    r16.mkdir()
    (r16 / "README.md").write_text(
        '<!-- RUN_COMMAND -->\npython -c "raise SystemExit(1)"\n<!-- /RUN_COMMAND -->\n',
        encoding="utf-8",
    )
    assert vg.check_v16_readme_command(r16).status == "FAIL"

    # V17: missing SRI fails
    r17 = tmp_path / "v17"
    (r17 / "dashboard" / "data").mkdir(parents=True)
    (r17 / "dashboard" / "index.html").write_text("<html/>", encoding="utf-8")
    (r17 / "dashboard" / "app.js").write_text("", encoding="utf-8")
    (r17 / "dashboard" / "vercel.json").write_text("{}", encoding="utf-8")
    (r17 / "dashboard" / "data" / "summary.json").write_text("{}", encoding="utf-8")
    assert vg.check_v17_dashboard_integrity(r17).status == "FAIL"

    # V19: missing defense_prep fails
    r19 = tmp_path / "v19"
    (r19 / "docs").mkdir(parents=True)
    assert vg.check_v19_docs_present(r19).status == "FAIL"

    # V20: p99 >= 500 us fails
    r20 = tmp_path / "v20"
    (r20 / "artifacts" / "full").mkdir(parents=True)
    sub = orjson.loads((ROOT / "artifacts" / "full" / "submission_numbers.json").read_bytes())
    sub["latency_bench"]["policy_step_p99_us"] = 999.0
    sub["toxicity_eval"] = {
        "test_id_auc": 0.55,
        "test_id_ece": 0.02,
        "test_ood_auc": 0.55,
        "test_ood_ece": 0.02,
    }
    sub["scenario_ci_95"] = [{"scenario": f"s{i}"} for i in range(8)]
    (r20 / "artifacts" / "full" / "submission_numbers.json").write_bytes(orjson.dumps(sub))
    with monkeypatch.context() as m:
        m.setattr(vc, "ROOT", r20)
        assert vc.check_v20_benchmarks().status == "FAIL"


def test_sim_gateway_cli_batch_and_eval_bench_smoke(tmp_path: Path) -> None:
    cfg, cfg_hash = load_config(ROOT / "configs" / "quick.yaml")
    arena = Arena(cfg.scenario, master_seed=2000)
    arena.register_agent("mm")
    gw = SimGateway(arena, "mm")
    snap_ev = gw.push_snapshot()
    assert snap_ev.ts_sim_ns == 0
    assert gw.last_market_data_ns() == 0
    assert gw.is_connected(0) is True
    assert len(gw.poll_events(0)) == 1
    assert gw.submit(Order("s1", "mm", Side.BUY, 100.0, 1, OrderType.POST_ONLY, 10)) is True
    assert gw.cancel("s1", 20) is True
    assert gw.replace("s1", Order("s2", "mm", Side.BUY, 100.0, 1, OrderType.POST_ONLY, 30)) is True
    assert isinstance(gw.query_open_orders(), tuple)
    assert gw.cancel_all(40) >= 0

    # Fast quick-batch helper check (2 seeds x 2 scenarios x 2s)
    small_cfg = cfg.model_copy(
        update={
            "eval": cfg.eval.model_copy(
                update={"quick_seeds": 2, "quick_scenarios": 2, "quick_episode_seconds": 2}
            )
        }
    )
    logger = configure_logging(clock=SimClock(0), run_id="t", seed=2000, component="test")
    batch_res = cli._run_quick_batch(
        small_cfg, cfg_hash, ROOT / "configs" / "quick.yaml", tmp_path / "qb", logger
    )
    assert batch_res["episodes_count"] == 4
    assert batch_res["status"] == "ok"

    # Warmup CLI check
    res_w = CliRunner().invoke(cli.app, ["warmup"])
    assert res_w.exit_code == 0

    # End-to-end runner pipeline smoke (`bench` at 2s)
    assert eval_runner.main(["replay"]) == 0
    bench_out = eval_runner.run_eval_pipeline(
        "bench", output_dir=tmp_path / "bench_out", episode_seconds_override=2
    )
    assert len(bench_out["a5_by_scenario"]) == 3  # type: ignore[arg-type]
    assert "test_id_auc" in bench_out["toxicity_eval"]  # type: ignore[operator]
