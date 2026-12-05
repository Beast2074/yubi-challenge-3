"""Verification check helpers shared by `aegis.tools.verify`."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

import orjson

ROOT = Path(__file__).resolve().parents[3]

TOP_LEVEL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "README.md",
        "SUBMISSION.md",
        "Dockerfile",
        "Makefile",
        "pyproject.toml",
        "uv.lock",
        "requirements.lock",
        ".gitignore",
        ".dockerignore",
        ".gitattributes",
        "src",
        "tests",
        "configs",
        "dashboard",
        "artifacts",
        "docs",
        ".git",
    }
)

REQUIRED_ROOT_ENTRIES: frozenset[str] = frozenset(
    {"README.md", "SUBMISSION.md", "Dockerfile", "src", "tests"}
)


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Result record for one verification gate."""

    check_id: str
    name: str
    status: str  # PASS | FAIL | SKIPPED | N/A
    evidence: str


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    """Run subprocess with UTF-8 output capture."""
    return subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def tail_line(proc: subprocess.CompletedProcess[str]) -> str:
    """Return final non-empty stdout/stderr line cleanly or exit-code fallback."""
    lines = (proc.stdout + "\n" + proc.stderr).strip().splitlines()
    return lines[-1] if lines else f"exit={proc.returncode}"


def find_uv_cmd() -> list[str] | None:
    """Locate `uv` executable on PATH or user-site Scripts without relying on venv."""
    uv_bin = shutil.which("uv")
    if uv_bin:
        return [uv_bin]
    candidates: list[Path] = [Path.home() / ".local" / "bin" / "uv"]
    appdata = Path.home() / "AppData" / "Roaming" / "Python"
    if appdata.exists():
        candidates.extend(appdata.glob("Python3*/Scripts/uv.exe"))
    for candidate in candidates:
        if candidate.is_file():
            return [str(candidate)]
    probe = run_cmd([sys.executable, "-m", "uv", "--version"])
    if probe.returncode == 0:
        return [sys.executable, "-m", "uv"]
    return None


def check_v01_layout() -> CheckResult:
    """V01: Validate required root entries and strict 17-entry top-level allowlist."""
    missing = sorted(e for e in REQUIRED_ROOT_ENTRIES if not (ROOT / e).exists())
    if missing:
        return CheckResult("V01", "Repo layout", "FAIL", f"Missing required entries: {missing}")

    unexpected: list[str] = []
    has_git = shutil.which("git") is not None and (ROOT / ".git").exists()
    container_ignored = frozenset(
        {".venv", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".hypothesis"}
    )
    for entry in sorted(ROOT.iterdir(), key=lambda p: p.name):
        if entry.name in TOP_LEVEL_ALLOWLIST or entry.name in container_ignored:
            continue
        if has_git and run_cmd(["git", "check-ignore", "-q", entry.name]).returncode == 0:
            continue
        unexpected.append(entry.name)

    if unexpected:
        return CheckResult(
            "V01", "Repo layout", "FAIL", f"Unexpected non-ignored top-level entries: {unexpected}"
        )

    gitattrs = ROOT / ".gitattributes"
    if not gitattrs.is_file() or "* text=auto eol=lf" not in gitattrs.read_text(encoding="utf-8"):
        return CheckResult(
            "V01", "Repo layout", "FAIL", ".gitattributes must contain '* text=auto eol=lf'"
        )
    return CheckResult(
        "V01",
        "Repo layout",
        "PASS",
        f"17-entry allowlist verified; {len(list(ROOT.iterdir()))} root entries checked",
    )


def _validate_exact_pins(deps: list[str], section: str) -> list[str]:
    errors: list[str] = []
    exact_re = re.compile(r"^[A-Za-z0-9._-]+(\[[A-Za-z0-9._,-]+\])?==[^\s;<>~!]+(\s*;.*)?$")
    for dep in deps:
        low = dep.lower()
        if "websockets" in low or "lightgbm" in low:
            errors.append(f"{section}: forbidden dropped dependency {dep!r}")
        if not exact_re.match(dep.strip()):
            errors.append(f"{section}: non-exact pin {dep!r}")
    return errors


def _validate_hashed_lock(path: Path) -> list[str]:
    if not path.is_file():
        return [f"Missing lockfile: {path.relative_to(ROOT).as_posix()}"]
    errors: list[str] = []
    pkg_count = 0
    has_hash = True
    current_pkg = ""
    runtime_only_forbidden = ("scipy", "scikit-learn", "optuna")
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("--hash="):
            if "sha256:" not in stripped:
                errors.append(f"{path.name}: non-sha256 hash on {current_pkg}")
            has_hash = True
            continue
        if stripped.startswith("-"):
            errors.append(f"{path.name}: unexpected pip option {stripped!r}")
            continue
        if not has_hash:
            errors.append(f"{path.name}: missing --hash for {current_pkg!r}")
        pkg_part = stripped.split(";", 1)[0].rstrip(" \\").strip()
        if "==" not in pkg_part:
            errors.append(f"{path.name}: missing == pin in {pkg_part!r}")
        pkg_name = pkg_part.split("==", 1)[0].lower()
        if pkg_name in {"websockets", "lightgbm"}:
            errors.append(f"{path.name}: forbidden dropped dependency {pkg_part!r}")
        if path.name == "requirements.lock" and pkg_name in runtime_only_forbidden:
            errors.append(
                f"{path.name}: heavy dev/full package {pkg_part!r} not allowed in runtime"
            )
        current_pkg = pkg_part
        has_hash = False
        pkg_count += 1
    if not has_hash:
        errors.append(f"{path.name}: missing --hash for {current_pkg!r}")
    if pkg_count == 0:
        errors.append(f"{path.name}: empty lockfile")
    return errors


def _validate_dockerfile(path: Path) -> list[str]:
    if not path.is_file():
        return ["Missing Dockerfile"]
    text = path.read_text(encoding="utf-8")
    errors: list[str] = []
    if "apt-get" in text:
        errors.append("Dockerfile must not invoke apt-get")

    from_lines = [line.strip() for line in text.splitlines() if line.strip().startswith("FROM ")]
    if not from_lines:
        errors.append("Dockerfile contains no FROM instruction")
    stage_aliases: set[str] = set()
    for line in from_lines:
        tokens = line.split()
        image_ref = tokens[1]
        is_internal = image_ref in stage_aliases
        if len(tokens) >= 4 and tokens[2].upper() == "AS":
            stage_aliases.add(tokens[3])
        if is_internal:
            continue
        if ":latest" in image_ref or not re.search(r":3\.12\.\d+-slim-bookworm", image_ref):
            errors.append(f"Dockerfile FROM must pin exact 3.12.x-slim-bookworm tag: {line!r}")

    pip_lines = [line.strip() for line in text.splitlines() if "pip install" in line]
    if not pip_lines:
        errors.append("Dockerfile has no pip install step")
    for line in pip_lines:
        if "--require-hashes" not in line or "--only-binary=:all:" not in line:
            errors.append(
                f"Dockerfile pip install missing --require-hashes/--only-binary=:all:: {line!r}"
            )
    return errors


def check_v03_pinning() -> CheckResult:
    """V03: Verify exact pins in pyproject.toml, uv.lock, hashed locks, and Dockerfile."""
    pyproject_path = ROOT / "pyproject.toml"
    if not pyproject_path.is_file():
        return CheckResult("V03", "Dependency pinning", "FAIL", "Missing pyproject.toml")

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project", {})
    errors: list[str] = []

    if project.get("requires-python") != "==3.12.*":
        errors.append(f"requires-python must be '==3.12.*', got {project.get('requires-python')!r}")

    errors.extend(_validate_exact_pins(list(project.get("dependencies", [])), "project"))
    for group_name, deps in project.get("optional-dependencies", {}).items():
        errors.extend(_validate_exact_pins(list(deps), f"optional.{group_name}"))
    for group_name, deps in data.get("dependency-groups", {}).items():
        errors.extend(_validate_exact_pins(list(deps), f"group.{group_name}"))

    for lock_rel in (
        Path("requirements.lock"),
        Path("configs/locks/requirements-dev.lock"),
        Path("configs/locks/requirements-full.lock"),
    ):
        errors.extend(_validate_hashed_lock(ROOT / lock_rel))

    errors.extend(_validate_dockerfile(ROOT / "Dockerfile"))

    if not (ROOT / "uv.lock").is_file():
        errors.append("Missing uv.lock")
    else:
        uv_cmd = find_uv_cmd()
        if uv_cmd is not None:
            chk = run_cmd([*uv_cmd, "lock", "--check"])
            if chk.returncode != 0:
                errors.append(f"uv lock --check failed: {(chk.stderr or chk.stdout).strip()}")

    if errors:
        return CheckResult("V03", "Dependency pinning", "FAIL", "; ".join(errors[:5]))
    return CheckResult(
        "V03",
        "Dependency pinning",
        "PASS",
        "Exact == pins, universal uv.lock, 3 sha256-hashed locks, and pinned Dockerfile verified",
    )


def check_v05_one_command_run() -> CheckResult:
    """V05: Execute quick config end-to-end twice and verify determinism and risk bounds."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        dir_a = tmp_path / "run_a"
        dir_b = tmp_path / "run_b"
        for out_dir in (dir_a, dir_b):
            proc = run_cmd(
                [
                    sys.executable,
                    "-m",
                    "aegis.cli",
                    "run",
                    "--config",
                    "configs/quick.yaml",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            if proc.returncode != 0:
                return CheckResult("V05", "One-command run", "FAIL", proc.stderr.strip()[:200])

        sa = orjson.loads((dir_a / "summary.json").read_bytes())
        sb = orjson.loads((dir_b / "summary.json").read_bytes())
        if sa["journal_hash"] != sb["journal_hash"] or sa["state_hash"] != sb["state_hash"]:
            return CheckResult("V05", "One-command run", "FAIL", "Repeated quick runs diverged")
        if abs(int(sa["final_inventory"])) > int(sa["q_max"]) or int(sa["fill_count"]) <= 0:
            return CheckResult("V05", "One-command run", "FAIL", f"Invalid summary bounds: {sa}")
        if (
            int(sa.get("episodes_count", 0)) != 30
            or int(sa.get("n_seeds", 0)) != 10
            or int(sa.get("n_scenarios", 0)) != 3
            or int(sa.get("episode_seconds", 0)) != 300
            or abs(int(sa.get("max_abs_inventory", 999))) > int(sa["q_max"])
        ):
            return CheckResult(
                "V05", "One-command run", "FAIL", f"Quick spec mismatch (expected 10x3x300s): {sa}"
            )
        return CheckResult(
            "V05",
            "One-command run",
            "PASS",
            (
                f"10x3x300s deterministic CLI run (eps={sa['episodes_count']}, "
                f"fills={sa['fill_count']}, mean_pnl={sa['pnl']}, hash={sa['state_hash'][:12]}...)"
            ),
        )


def check_v06_determinism() -> CheckResult:
    """V06: Verify Arena two-run determinism and event-sourced journal replay parity."""
    from aegis.core.config import load_config
    from aegis.core.types import Order, OrderType, Side
    from aegis.exchange.engine import Arena, LatencyModel
    from aegis.exchange.journal import replay_journal

    cfg, _ = load_config(ROOT / "configs" / "quick.yaml")

    def _run_once() -> tuple[str, str, bytes]:
        arena = Arena(cfg.scenario, master_seed=cfg.master_seed)
        for aid in ("mm", "taker"):
            arena.register_agent(aid, latency=LatencyModel(200.0, 0.25))
        for i in range(40):
            side = Side.BUY if i % 2 == 0 else Side.SELL
            price = 100.00 if side == Side.BUY else 100.00 + (i % 3) * 0.01
            arena.schedule_submit(
                Order(
                    client_order_id=f"v06-{i}",
                    agent_id="mm" if i % 3 == 0 else "taker",
                    side=side,
                    price=round(price, 2),
                    qty=(i % 4) + 1,
                    order_type=OrderType.LIMIT,
                    ts_sim_ns=i * 10_000,
                )
            )
        res = arena.run()
        return res.journal_hash, res.state_hash, arena.journal.journal_bytes()

    jh_a, sh_a, raw_a = _run_once()
    jh_b, sh_b, raw_b = _run_once()
    if raw_a != raw_b or jh_a != jh_b or sh_a != sh_b:
        return CheckResult("V06", "Determinism", "FAIL", "Two identical Arena runs diverged")

    rep = replay_journal(
        raw_a,
        tick_size=cfg.scenario.tick_size,
        lot_size=cfg.scenario.lot_size,
        maker_rebate_per_share=cfg.scenario.maker_rebate_per_share,
        taker_fee_per_share=cfg.scenario.taker_fee_per_share,
    )
    if rep.journal_hash != jh_a or rep.state_hash != sh_a:
        return CheckResult("V06", "Determinism", "FAIL", "Replay hash mismatched live run")
    return CheckResult(
        "V06", "Determinism", "PASS", f"Arena + replay hashes identical ({sh_a[:12]}...)"
    )


def check_v07_tests_and_coverage() -> CheckResult:
    """V07: Run pytest with branch coverage (non-perf) + uninstrumented perf SLA checks."""
    py = sys.executable
    (ROOT / "artifacts").mkdir(parents=True, exist_ok=True)
    cov_path = ROOT / "artifacts" / "coverage.json"
    junit_path = ROOT / "artifacts" / "junit_v07.xml"
    junit_perf = ROOT / "artifacts" / "junit_v07_perf.xml"
    proc = run_cmd(
        [
            py,
            "-m",
            "pytest",
            "-q",
            "--ignore=tests/perf",
            "--cov=src/aegis",
            "--cov-branch",
            f"--cov-report=json:{cov_path}",
            f"--junitxml={junit_path}",
        ]
    )
    if proc.returncode != 0:
        return CheckResult(
            "V07", "Test suite & coverage", "FAIL", f"pytest failed: {tail_line(proc)}"
        )
    perf_proc = run_cmd([py, "-m", "pytest", "-q", "tests/perf", f"--junitxml={junit_perf}"])
    if perf_proc.returncode != 0:
        return CheckResult(
            "V07", "Test suite & coverage", "FAIL", f"perf tests failed: {tail_line(perf_proc)}"
        )
    if not cov_path.is_file():
        return CheckResult("V07", "Test suite & coverage", "FAIL", "Missing coverage.json")
    cov_data = orjson.loads(cov_path.read_bytes())
    pct = float(cov_data["totals"]["percent_covered"])
    if pct < 85.0:
        return CheckResult(
            "V07", "Test suite & coverage", "FAIL", f"Branch coverage {pct:.2f}% < 85.0%"
        )
    return CheckResult(
        "V07", "Test suite & coverage", "PASS", f"All pytest passed; branch coverage={pct:.2f}%"
    )


def check_v10_stress_adversarial() -> CheckResult:
    """V10: Verify 3x stress summary invariants and run adversarial pytest checks."""
    stress_file = ROOT / "artifacts" / "full" / "stress_summary.json"
    if not stress_file.is_file():
        return CheckResult(
            "V10", "Stress and adversarial", "FAIL", "Missing artifacts/full/stress_summary.json"
        )
    st = orjson.loads(stress_file.read_bytes())
    if not st.get("invariant_inv01_ok") or int(st.get("episodes_run", 0)) < 30:
        return CheckResult("V10", "Stress and adversarial", "FAIL", f"Stress gate invalid: {st}")
    proc = run_cmd([sys.executable, "-m", "pytest", "tests/adversarial", "-q"])
    if proc.returncode != 0:
        return CheckResult("V10", "Stress and adversarial", "FAIL", proc.stderr.strip()[:200])
    return CheckResult(
        "V10",
        "Stress and adversarial",
        "PASS",
        (
            f"3x stress max|inv|={st['max_observed_abs_inventory']}<={st['q_max']}; "
            "adversarial suite passed"
        ),
    )


def check_v12_artifact_provenance() -> CheckResult:
    """V12: Verify full artifact freshness, manifest, weights hash, 1800s spec, and test splits."""
    import hashlib

    from aegis.core.hashing import compute_code_config_sha256

    full_dir = ROOT / "artifacts" / "full"
    req_files = (
        "env.json",
        "manifest.json",
        "results.json",
        "ablation.json",
        "league.json",
        "submission_numbers.json",
        "stress_summary.json",
    )
    missing = [f for f in req_files if not (full_dir / f).is_file()]
    if missing:
        return CheckResult(
            "V12", "Artifact provenance", "FAIL", f"Missing artifacts/full/{missing}"
        )

    manifest = orjson.loads((full_dir / "manifest.json").read_bytes())
    expected_code_sha = compute_code_config_sha256(ROOT)
    if manifest.get("code_config_sha256") != expected_code_sha:
        return CheckResult(
            "V12",
            "Artifact provenance",
            "FAIL",
            "Stale artifacts/full: code_config_sha256 does not match current src/configs",
        )
    if (
        int(manifest.get("episode_seconds", 0)) != 1800
        or int(manifest.get("n_main_seeds", 0)) != 200
        or int(manifest.get("n_scenarios", 0)) != 8
    ):
        return CheckResult(
            "V12",
            "Artifact provenance",
            "FAIL",
            f"Manifest does not match 200x8x1800s spec: {manifest}",
        )

    w_path = ROOT / "configs" / "agents" / "toxicity_weights.json"
    actual_w = (
        hashlib.sha256(w_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if w_path.is_file()
        else "missing"
    )
    if manifest.get("toxicity_weights_sha256") != actual_w:
        return CheckResult(
            "V12", "Artifact provenance", "FAIL", "toxicity_weights SHA-256 mismatch"
        )

    results = orjson.loads((full_dir / "results.json").read_bytes())
    ablation = orjson.loads((full_dir / "ablation.json").read_bytes())
    if len(results) < 1600 or len(ablation) < 1440:
        return CheckResult(
            "V12",
            "Artifact provenance",
            "FAIL",
            f"Expected >=1600 A5 & >=1440 ablation episodes, got {len(results)} / {len(ablation)}",
        )
    bad_seeds = [r["seed"] for r in results if not (2000 <= int(r["seed"]) <= 2199)]
    if bad_seeds:
        return CheckResult(
            "V12", "Artifact provenance", "FAIL", f"Non-test seeds in full results: {bad_seeds[:5]}"
        )
    return CheckResult(
        "V12",
        "Artifact provenance",
        "PASS",
        f"{len(results)}x1800s test episodes verified in [2000,2199]; provenance fresh",
    )


def check_v20_benchmarks() -> CheckResult:
    """V20: Verify full benchmarks, toxicity test/OOD AUC+ECE, INV-14 SLA, league, and replay."""
    sub_path = ROOT / "artifacts" / "full" / "submission_numbers.json"
    if not sub_path.is_file():
        return CheckResult("V20", "Benchmarks produced", "FAIL", "Missing submission_numbers.json")
    sub = orjson.loads(sub_path.read_bytes())
    lat = sub.get("latency_bench", {})
    rep = sub.get("replay_audit", {})
    tox = sub.get("toxicity_eval", {})
    if (
        len(sub.get("a5_by_scenario", [])) != 8
        or len(sub.get("scenario_ci_95", [])) != 8
        or len(sub.get("ablation_overall", [])) != 6
        or not sub.get("league_standings")
    ):
        return CheckResult("V20", "Benchmarks produced", "FAIL", "Incomplete benchmark tables")
    if not {"test_id_auc", "test_id_ece", "test_ood_auc", "test_ood_ece"}.issubset(tox.keys()):
        return CheckResult("V20", "Benchmarks produced", "FAIL", "Missing toxicity test/OOD eval")
    if (
        float(lat.get("policy_step_p99_us", 9999)) >= 500.0
        or float(lat.get("arena_full_events_per_s", 0)) < 20_000
    ):
        return CheckResult("V20", "Benchmarks produced", "FAIL", f"INV-14 SLA failed: {lat}")
    if not rep.get("exact_deterministic") or not rep.get("conservative_le_exact"):
        return CheckResult("V20", "Benchmarks produced", "FAIL", f"Replay audit failed: {rep}")
    return CheckResult(
        "V20",
        "Benchmarks produced",
        "PASS",
        (
            f"8 scenarios (1800s), CI+tox(ID/OOD), 6 ablations, league & replay; "
            f"p99={lat['policy_step_p99_us']}us, arena={lat['arena_full_events_per_s']} ev/s"
        ),
    )


def check_v08_lint_types() -> CheckResult:
    """V08: Run ruff check, ruff format --check, and mypy --strict src."""
    py = sys.executable
    cmds = (
        ("ruff check", [py, "-m", "ruff", "check", "src", "tests"]),
        ("ruff format", [py, "-m", "ruff", "format", "--check", "src", "tests"]),
        ("mypy strict", [py, "-m", "mypy", "--strict", "src"]),
    )
    for label, cmd in cmds:
        proc = run_cmd(cmd)
        if proc.returncode != 0:
            return CheckResult(
                "V08", "Lint and types", "FAIL", f"{label} failed: {tail_line(proc)}"
            )
    return CheckResult(
        "V08", "Lint and types", "PASS", "ruff check, ruff format --check, and mypy --strict passed"
    )
