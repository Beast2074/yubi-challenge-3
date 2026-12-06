"""Verification check helpers shared by `aegis.tools.verify`."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from aegis.tools.verify_pinning import (
    find_uv_cmd as _find_uv_cmd_for_root,
)
from aegis.tools.verify_pinning import (
    validate_dockerfile as _validate_dockerfile,
)
from aegis.tools.verify_pinning import (
    validate_exact_pins as _validate_exact_pins,
)
from aegis.tools.verify_pinning import (
    validate_hashed_lock as _validate_hashed_lock_with_root,
)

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
    """Locate `uv` executable cleanly."""
    return _find_uv_cmd_for_root(ROOT)


def _validate_hashed_lock(path: Path) -> list[str]:
    return _validate_hashed_lock_with_root(path, root=ROOT)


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
    """V05: Execute quick Docker container twice offline (`--cpus=2 --memory=2g --network none`)."""
    docker_exe = shutil.which("docker")
    if docker_exe is None:
        if Path("/.dockerenv").exists():
            return CheckResult(
                "V05", "One-command run", "SKIPPED", "Inside container without Docker CLI"
            )
        return CheckResult("V05", "One-command run", "FAIL", "Docker CLI not found")

    cmd = [
        docker_exe,
        "run",
        "--rm",
        "--cpus=2",
        "--memory=2g",
        "--network",
        "none",
        "aegis:latest",
    ]
    summaries: list[dict[str, Any]] = []
    durations: list[float] = []
    for _ in range(2):
        t0 = time.monotonic()
        proc = run_cmd(cmd)
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            return CheckResult("V05", "One-command run", "FAIL", tail_line(proc))
        if dt >= 120.0:
            return CheckResult("V05", "One-command run", "FAIL", f"Docker run took {dt:.1f}s>=120s")
        json_line = next(
            (
                ln.strip()
                for ln in reversed(proc.stdout.splitlines())
                if ln.strip().startswith("{") and '"state_hash"' in ln
            ),
            "",
        )
        if not json_line:
            return CheckResult("V05", "One-command run", "FAIL", "Missing summary JSON from Docker")
        summaries.append(orjson.loads(json_line))
        durations.append(dt)

    sa, sb = summaries[0], summaries[1]
    if sa["journal_hash"] != sb["journal_hash"] or sa["state_hash"] != sb["state_hash"]:
        return CheckResult(
            "V05", "One-command run", "FAIL", "Repeated offline Docker runs diverged"
        )
    q_max = int(sa["q_max"])
    if abs(int(sa["final_inventory"])) > q_max or int(sa["fill_count"]) <= 0:
        return CheckResult("V05", "One-command run", "FAIL", f"Invalid summary bounds: {sa}")
    if (
        int(sa.get("episodes_count", 0)) != 30
        or int(sa.get("n_seeds", 0)) != 10
        or int(sa.get("n_scenarios", 0)) != 3
        or int(sa.get("episode_seconds", 0)) != 300
        or abs(int(sa.get("max_abs_inventory", 999))) > q_max
    ):
        return CheckResult(
            "V05", "One-command run", "FAIL", f"Quick spec mismatch (expected 10x3x300s): {sa}"
        )
    return CheckResult(
        "V05",
        "One-command run",
        "PASS",
        (
            f"Docker offline 10x3x300s ({durations[0]:.1f}s/{durations[1]:.1f}s, "
            f"eps=30, fills={sa['fill_count']}, hash={str(sa['state_hash'])[:12]}...)"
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
    branch_pct = float(cov_data["totals"].get("percent_branches_covered", 0.0))
    if pct < 85.0:
        return CheckResult(
            "V07",
            "Test suite & coverage",
            "FAIL",
            f"Combined line+branch coverage {pct:.2f}% < 85.0% (branch-only={branch_pct:.2f}%)",
        )
    return CheckResult(
        "V07",
        "Test suite & coverage",
        "PASS",
        f"All pytest passed; combined line+branch={pct:.2f}% (branch-only={branch_pct:.2f}%)",
    )


def check_v10_stress_adversarial() -> CheckResult:
    """V10: Verify 3x stress summary invariants and run adversarial pytest checks."""
    from aegis.tools.verify_artifact_checks import run_v10_stress_adversarial

    return run_v10_stress_adversarial(ROOT, run_cmd)


def check_v12_artifact_provenance() -> CheckResult:
    """V12: Verify full artifact freshness, manifest, weights hash, 1800s spec, and test splits."""
    from aegis.tools.verify_artifact_checks import run_v12_artifact_provenance

    return run_v12_artifact_provenance(ROOT)


def check_v20_benchmarks() -> CheckResult:
    """V20: Verify full benchmarks, toxicity test/OOD AUC+ECE, INV-14 SLA, league, and replay."""
    from aegis.tools.verify_artifact_checks import run_v20_benchmarks

    return run_v20_benchmarks(ROOT)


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
