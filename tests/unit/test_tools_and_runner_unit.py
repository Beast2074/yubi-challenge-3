"""Fast unit tests for verification tooling, CLI task dispatch, reports, and eval helpers."""

from __future__ import annotations

from pathlib import Path

import orjson
import pytest

from aegis.eval.ablation import compare_ablation_paired, execute_parallel_tasks
from aegis.eval.latency_bench import default_bench_config, run_latency_benchmark
from aegis.eval.league import run_league_suite
from aegis.eval.runner import (
    build_env_metadata,
    load_all_scenarios,
    load_base_config,
    run_replay_verification,
)
from aegis.tools import generate_reports, tasks, verify
from aegis.tools.verify_checks import (
    CheckResult,
    check_v01_layout,
    check_v03_pinning,
    check_v06_determinism,
    check_v12_artifact_provenance,
    check_v20_benchmarks,
)
from aegis.tools.verify_gates import (
    check_v02_submission_md,
    check_v09_invariant_coverage,
    check_v11_no_hardcoding_leakage,
    check_v13_secrets_and_size,
    check_v15_git_and_deadline,
    check_v16_readme_command,
    check_v17_dashboard_integrity,
    check_v19_docs_present,
)

ROOT = Path(__file__).resolve().parents[2]


def test_verify_formatting_and_fast_checks() -> None:
    res = [
        check_v01_layout(),
        check_v03_pinning(),
        check_v06_determinism(),
        check_v12_artifact_provenance(),
        check_v15_git_and_deadline(),
        check_v20_benchmarks(),
    ]
    for r in res:
        assert r.status == "PASS", f"{r.check_id}: {r.evidence}"
    report = verify.format_report(res)
    assert "| ID  | Check | Status | Evidence |" in report
    assert "V06" in report


def test_tasks_dispatch_and_error_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit) as exc:
        tasks.main(["nonexistent-target"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        tasks.main([])
    assert exc2.value.code == 2
    assert tasks._not_implemented("Phase P99")([]) == 2
    assert Path(tasks._python_exe()).exists()
    seen: list[list[str]] = []
    monkeypatch.setattr(tasks, "_run", lambda cmd: (seen.append(cmd), 0)[1])
    for name in ("lint", "report", "dashboard", "replay", "bench", "stress", "full"):
        assert tasks.main([name]) == 0
    assert len(seen) == 9


def test_generate_reports_cli_tmp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "artifacts" / "full").mkdir(parents=True)
    (tmp_path / "configs" / "agents").mkdir(parents=True)
    for rel in (
        "artifacts/full/submission_numbers.json",
        "artifacts/full/manifest.json",
        "artifacts/full/env.json",
        "configs/agents/toxicity_weights.json",
        "configs/risk.yaml",
    ):
        (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())

    counts = generate_reports.generate_all(mode="all", root=tmp_path)
    assert counts["submission_words"] <= 780
    assert (tmp_path / "dashboard" / "data" / "summary.json").is_file()
    assert (tmp_path / "README.md").is_file()
    assert (tmp_path / "SUBMISSION.md").is_file()

    monkeypatch.setattr(generate_reports, "ROOT", ROOT)
    assert generate_reports.main(["--mode", "dashboard"]) == 0


def test_verify_gates_catch_tampering_and_violations(tmp_path: Path) -> None:
    bad_src = tmp_path / "src" / "aegis"
    for d in ("core", "strategy", "risk", "oms", "gateway", "exchange", "world", "toxicity"):
        (bad_src / d).mkdir(parents=True, exist_ok=True)
    (bad_src / "toxicity" / "trainer.py").write_text("x = 1\n", encoding="utf-8")
    (bad_src / "toxicity" / "model.py").write_text("x = 1\n", encoding="utf-8")
    (bad_src / "strategy" / "bad.py").write_text(
        "import sklearn\nimport time\nt = time.time()\nprint(t)\n", encoding="utf-8"
    )
    assert check_v11_no_hardcoding_leakage(tmp_path).status == "FAIL"

    (tmp_path / ".git").mkdir(exist_ok=True)
    assert check_v13_secrets_and_size(tmp_path).status == "FAIL"

    (tmp_path / "README.md").write_text("# No marker\n", encoding="utf-8")
    assert check_v16_readme_command(tmp_path).status == "FAIL"

    dash = tmp_path / "dashboard" / "data"
    dash.mkdir(parents=True, exist_ok=True)
    (tmp_path / "dashboard" / "index.html").write_text("<html/>", encoding="utf-8")
    (tmp_path / "dashboard" / "app.js").write_text("", encoding="utf-8")
    (tmp_path / "dashboard" / "vercel.json").write_text("{}", encoding="utf-8")
    (dash / "summary.json").write_bytes(orjson.dumps({"a5_by_scenario": []}))
    assert check_v17_dashboard_integrity(tmp_path).status == "FAIL"

    assert check_v19_docs_present(tmp_path).status == "FAIL"

    (tmp_path / "SUBMISSION.md").write_text("word " * 805, encoding="utf-8")
    assert check_v02_submission_md(tmp_path).status == "FAIL"


def test_v09_catches_missing_markers(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_empty.py").write_text("def test_ok():\n    assert True\n")
    res = check_v09_invariant_coverage(tmp_path)
    assert res.status == "FAIL"
    assert "INV-01" in res.evidence


def test_eval_smoke_ablation_league_replay_and_small_bench() -> None:
    cfg = load_base_config()
    scenarios = load_all_scenarios()
    assert len(scenarios) == 8
    env_meta = build_env_metadata()
    assert "python" in env_meta

    cfg_d = cfg.model_dump(mode="python")
    sc_d = scenarios[0].model_dump(mode="python")
    tasks_list = [(v, sc_d, cfg_d, 1000 + s, 2) for v in ("A0", "A1", "A2", "A5") for s in (0, 1)]
    ab_res = execute_parallel_tasks(tasks_list, max_workers=1)
    assert len(ab_res) == 8
    comparisons = compare_ablation_paired(ab_res, baselines=("A0", "A1", "A2"), n_resamples=100)
    assert len(comparisons) == 3

    standings = run_league_suite(cfg, [scenarios[0]], [1000], episode_seconds=2)
    assert len(standings) >= 5

    rep = run_replay_verification(cfg)
    assert rep["exact_deterministic"] is True
    assert rep["conservative_le_exact"] is True

    lat = run_latency_benchmark(
        default_bench_config(), book_orders=200, arena_events=200, policy_iters=50, warmup_iters=10
    )
    assert lat.n_iterations == 50
    _ = CheckResult("X", "X", "PASS", "ok")
