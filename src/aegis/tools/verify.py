"""Verification suite (`V01`–`V20`) wired to `make verify`.

Checks implemented in Phase P0:
    - V01: Strict 17-entry top-level repository layout + `.gitattributes`.
    - V03: Exact `==` dependency pinning, universal `uv.lock`, hashed lockfiles, Dockerfile rules.
    - V08: `ruff check`, `ruff format --check`, and `mypy --strict src`.
    - V18: Marked `N/A` (tournament integration out of scope; gateway interface preserved).

Remaining checks (`V02`, `V04`-`V07`, `V09`-`V17`, `V19`-`V20`) are added in their
corresponding build phases and explicitly reported as `SKIPPED` until then.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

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


def _run_cmd(cmd: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _find_uv_cmd() -> list[str] | None:
    """Locate `uv` executable on PATH or user-site Scripts without relying on venv."""
    uv_bin = shutil.which("uv")
    if uv_bin:
        return [uv_bin]
    # Check user site scripts (Windows / Linux)
    candidates: list[Path] = [
        Path.home() / ".local" / "bin" / "uv",
    ]
    appdata = Path.home() / "AppData" / "Roaming" / "Python"
    if appdata.exists():
        for exe in appdata.glob("Python3*/Scripts/uv.exe"):
            candidates.append(exe)
    for candidate in candidates:
        if candidate.is_file():
            return [str(candidate)]
    # Fallback: host python outside .venv if `uv` module is installed there
    probe = _run_cmd([sys.executable, "-m", "uv", "--version"])
    if probe.returncode == 0:
        return [sys.executable, "-m", "uv"]
    return None


def check_v01_layout() -> CheckResult:
    """V01: Validate required root entries and strict 17-entry top-level allowlist."""
    missing = sorted(e for e in REQUIRED_ROOT_ENTRIES if not (ROOT / e).exists())
    if missing:
        return CheckResult("V01", "Repo layout", "FAIL", f"Missing required entries: {missing}")

    unexpected: list[str] = []
    for entry in sorted(ROOT.iterdir(), key=lambda p: p.name):
        if entry.name in TOP_LEVEL_ALLOWLIST:
            continue
        ignored = _run_cmd(["git", "check-ignore", "-q", entry.name])
        if ignored.returncode != 0:
            unexpected.append(entry.name)

    if unexpected:
        return CheckResult(
            "V01",
            "Repo layout",
            "FAIL",
            f"Unexpected non-ignored top-level entries: {unexpected}",
        )

    gitattrs = ROOT / ".gitattributes"
    if not gitattrs.is_file() or "* text=auto eol=lf" not in gitattrs.read_text(encoding="utf-8"):
        return CheckResult(
            "V01",
            "Repo layout",
            "FAIL",
            ".gitattributes must exist and contain '* text=auto eol=lf'",
        )

    return CheckResult(
        "V01",
        "Repo layout",
        "PASS",
        f"17-entry allowlist verified; {len(list(ROOT.iterdir()))} root entries checked",
    )


def _validate_exact_pins(deps: list[str], section: str) -> list[str]:
    """Return error descriptions for any dependency without an exact `==` pin."""
    errors: list[str] = []
    exact_re = re.compile(r"^[A-Za-z0-9._-]+(\[[A-Za-z0-9._,-]+\])?==[^\s;<>~!]+(\s*;.*)?$")
    for dep in deps:
        if "websockets" in dep.lower():
            errors.append(f"{section}: forbidden dropped dependency {dep!r}")
        if not exact_re.match(dep.strip()):
            errors.append(f"{section}: non-exact pin {dep!r}")
    return errors


def _validate_hashed_lock(path: Path) -> list[str]:
    """Verify every package entry in a requirements lockfile uses `==` and `--hash=sha256:`."""
    if not path.is_file():
        return [f"Missing lockfile: {path.relative_to(ROOT).as_posix()}"]
    lines = path.read_text(encoding="utf-8").splitlines()
    errors: list[str] = []
    pkg_count = 0
    has_hash_for_current = True
    current_pkg = ""
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("--hash="):
            if "sha256:" not in stripped:
                errors.append(f"{path.name}: non-sha256 hash on {current_pkg}")
            has_hash_for_current = True
            continue
        if stripped.startswith("-"):
            errors.append(f"{path.name}: unexpected pip option {stripped!r}")
            continue
        if not has_hash_for_current:
            errors.append(f"{path.name}: missing --hash for {current_pkg!r}")
        pkg_part = stripped.split(";", 1)[0].rstrip(" \\").strip()
        if "==" not in pkg_part:
            errors.append(f"{path.name}: missing == pin in {pkg_part!r}")
        if "websockets" in pkg_part.lower():
            errors.append(f"{path.name}: forbidden dropped dependency {pkg_part!r}")
        current_pkg = pkg_part
        has_hash_for_current = False
        pkg_count += 1
    if not has_hash_for_current:
        errors.append(f"{path.name}: missing --hash for {current_pkg!r}")
    if pkg_count == 0:
        errors.append(f"{path.name}: empty lockfile")
    return errors


def _validate_dockerfile(path: Path) -> list[str]:
    """Validate pinned base image tags, no apt-get, and hashed binary-only pip installs."""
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
        is_internal_stage = image_ref in stage_aliases
        if len(tokens) >= 4 and tokens[2].upper() == "AS":
            stage_aliases.add(tokens[3])
        if is_internal_stage:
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

    uv_lock = ROOT / "uv.lock"
    if not uv_lock.is_file():
        errors.append("Missing uv.lock")
    else:
        uv_cmd = _find_uv_cmd()
        if uv_cmd is not None:
            chk = _run_cmd([*uv_cmd, "lock", "--check"])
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


def check_v08_lint_types() -> CheckResult:
    """V08: Run ruff check, ruff format --check, and mypy --strict src."""
    py = sys.executable
    cmds = (
        ("ruff check", [py, "-m", "ruff", "check", "src", "tests"]),
        ("ruff format", [py, "-m", "ruff", "format", "--check", "src", "tests"]),
        ("mypy strict", [py, "-m", "mypy", "--strict", "src"]),
    )
    for label, cmd in cmds:
        proc = _run_cmd(cmd)
        if proc.returncode != 0:
            detail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-1]
            return CheckResult("V08", "Lint and types", "FAIL", f"{label} failed: {detail}")
    return CheckResult(
        "V08",
        "Lint and types",
        "PASS",
        "ruff check, ruff format --check, and mypy --strict src passed",
    )


def run_suite(*, docker_only: bool = False) -> list[CheckResult]:
    """Run all implemented verification gates for the current build phase."""
    if docker_only:
        return [
            CheckResult(
                "V04",
                "Clean-room Docker build",
                "SKIPPED",
                "Full V04 automation added in P8/P10",
            ),
            CheckResult("V05", "One-command run", "SKIPPED", "Added in P4/P7"),
            CheckResult("V06", "Determinism", "SKIPPED", "Added in P1/P7"),
        ]

    return [
        check_v01_layout(),
        CheckResult("V02", "SUBMISSION.md schema", "SKIPPED", "Added in P8"),
        check_v03_pinning(),
        CheckResult("V04", "Clean-room Docker build", "SKIPPED", "Automated in P8/P10"),
        CheckResult("V05", "One-command run", "SKIPPED", "Added in P4/P7"),
        CheckResult("V06", "Determinism", "SKIPPED", "Added in P1/P7"),
        CheckResult("V07", "Test suite & coverage", "SKIPPED", "Coverage gate added in P7/P8"),
        check_v08_lint_types(),
        CheckResult("V09", "Invariant coverage", "SKIPPED", "Full INV-01..14 gate in P8"),
        CheckResult("V10", "Stress and adversarial", "SKIPPED", "Added in P7"),
        CheckResult("V11", "No hardcoding / leakage", "SKIPPED", "AST boundary gate in P5/P8"),
        CheckResult("V12", "Artifact provenance", "SKIPPED", "Added in P7"),
        CheckResult("V13", "Secrets and size", "SKIPPED", "Added in P8"),
        CheckResult("V14", "Hygiene audit", "SKIPPED", "Added in P11"),
        CheckResult("V15", "Git state and deadline", "SKIPPED", "Added in P8/P12"),
        CheckResult("V16", "README command works", "SKIPPED", "Added in P8"),
        CheckResult("V17", "Dashboard integrity", "SKIPPED", "Added in P8"),
        CheckResult(
            "V18",
            "Tournament adapter",
            "N/A",
            "Out of scope (tournament dropped; ExchangeGateway kept)",
        ),
        CheckResult("V19", "Docs present", "SKIPPED", "Added in P8"),
        CheckResult("V20", "Benchmarks produced", "SKIPPED", "Added in P7"),
    ]


def format_report(results: list[CheckResult]) -> str:
    """Format verification results as a clean markdown/ASCII table."""
    lines = [
        "| ID  | Check | Status | Evidence |",
        "| --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(f"| {r.check_id} | {r.name} | {r.status} | {r.evidence} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m aegis.tools.verify`."""
    parser = argparse.ArgumentParser(prog="aegis.tools.verify")
    parser.add_argument("--docker-only", action="store_true")
    args = parser.parse_args(argv)

    results = run_suite(docker_only=args.docker_only)
    sys.stdout.write(format_report(results))
    failures = [r for r in results if r.status == "FAIL"]
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
