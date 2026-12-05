"""Cross-platform task dispatcher backing every Makefile target.

Uses Python standard library modules only so `make run` works on fresh hosts
without an activated project virtualenv.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT / "src"


def _python_exe() -> str:
    """Prefer repository `.venv` Python when present, else current interpreter."""
    candidates = [
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> int:
    """Execute a subprocess from repository root and stream output."""
    merged_env = os.environ.copy()
    existing_pp = merged_env.get("PYTHONPATH", "")
    merged_env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_DIR)
    )
    merged_env.setdefault("OPENBLAS_NUM_THREADS", "1")
    merged_env.setdefault("OMP_NUM_THREADS", "1")
    if env:
        merged_env.update(env)
    proc = subprocess.run(cmd, cwd=ROOT, env=merged_env, check=False)
    return proc.returncode


def task_run(extra_args: list[str]) -> int:
    """Build Docker image and run the quick end-to-end container."""
    del extra_args
    t0 = time.monotonic()
    rc = _run(["docker", "build", "-t", "aegis", "."])
    if rc != 0:
        return rc
    rc = _run(
        [
            "docker",
            "run",
            "--rm",
            "--cpus=2",
            "--memory=2g",
            "--network",
            "none",
            "aegis",
        ]
    )
    elapsed = time.monotonic() - t0
    sys.stdout.write(f"Docker build+run finished in {elapsed:.2f}s (exit={rc})\n")
    return rc


def task_docker(extra_args: list[str]) -> int:
    """Alias for `run` matching standard README command."""
    return task_run(extra_args)


def task_run_local(extra_args: list[str]) -> int:
    """Run the quick config directly inside the local environment."""
    return _run(
        [_python_exe(), "-m", "aegis.cli", "run", "--config", "configs/quick.yaml", *extra_args]
    )


def task_lint(extra_args: list[str]) -> int:
    """Run ruff check, ruff format --check, and mypy --strict src."""
    del extra_args
    py = _python_exe()
    for cmd in (
        [py, "-m", "ruff", "check", "src", "tests"],
        [py, "-m", "ruff", "format", "--check", "src", "tests"],
        [py, "-m", "mypy", "--strict", "src"],
    ):
        rc = _run(cmd)
        if rc != 0:
            return rc
    return 0


def task_test(extra_args: list[str]) -> int:
    """Run fast local pytest suite."""
    return _run([_python_exe(), "-m", "pytest", "-q", *extra_args])


def task_test_docker(extra_args: list[str]) -> int:
    """Build test Docker target and run tests inside container."""
    del extra_args
    rc = _run(["docker", "build", "--target", "test", "-t", "aegis-test", "."])
    if rc != 0:
        return rc
    return _run(["docker", "run", "--rm", "aegis-test"])


def task_test_full(extra_args: list[str]) -> int:
    """Run full pytest suite with branch coverage report."""
    (ROOT / "artifacts").mkdir(parents=True, exist_ok=True)
    return _run(
        [
            _python_exe(),
            "-m",
            "pytest",
            "-q",
            "--cov=src/aegis",
            "--cov-branch",
            "--cov-report=json:artifacts/coverage.json",
            "--cov-report=term-missing",
            *extra_args,
        ]
    )


def task_check(extra_args: list[str]) -> int:
    """Run lint + fast pytest suite."""
    rc = task_lint([])
    if rc != 0:
        return rc
    return task_test(extra_args)


def task_verify(extra_args: list[str]) -> int:
    """Run automated verification suite (`V01`–`V20`, `V18=N/A`)."""
    return _run([_python_exe(), "-m", "aegis.tools.verify", *extra_args])


def task_verify_docker(extra_args: list[str]) -> int:
    """Run Docker-only verification subset (`V04`–`V06`)."""
    return _run([_python_exe(), "-m", "aegis.tools.verify", "--docker-only", *extra_args])


def task_clean(extra_args: list[str]) -> int:
    """Remove local caches and transient verification outputs."""
    del extra_args
    cache_dirs = {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".hypothesis",
    }
    for dirpath, dirnames, _ in os.walk(ROOT):
        p = Path(dirpath)
        if ".git" in p.parts or ".venv" in p.parts:
            dirnames[:] = []
            continue
        for d in list(dirnames):
            if d in cache_dirs:
                shutil.rmtree(p / d, ignore_errors=True)
                dirnames.remove(d)
    for transient in (ROOT / "artifacts" / "verification", ROOT / "artifacts" / "quick"):
        if transient.exists():
            shutil.rmtree(transient, ignore_errors=True)
    return 0


def task_train(extra_args: list[str]) -> int:
    """Train leak-free Tier-1 toxicity model and offline Tier-2 benchmark."""
    del extra_args
    return _run([_python_exe(), "-m", "aegis.toxicity.trainer"])


def task_bench(extra_args: list[str]) -> int:
    """Run quick paired ablation & latency benchmark suite."""
    return _run([_python_exe(), "-m", "aegis.eval.runner", "bench", *extra_args])


def task_stress(extra_args: list[str]) -> int:
    """Run 3x arrival/volatility stress tests."""
    return _run([_python_exe(), "-m", "aegis.eval.runner", "stress", *extra_args])


def task_full(extra_args: list[str]) -> int:
    """Run full held-out 200-seed x 8-scenario evaluation suite."""
    return _run([_python_exe(), "-m", "aegis.eval.runner", "full", *extra_args])


def task_replay(extra_args: list[str]) -> int:
    """Verify deterministic journal replay under EXACT & CONSERVATIVE fill models."""
    return _run([_python_exe(), "-m", "aegis.eval.runner", "replay", *extra_args])


def task_report(extra_args: list[str]) -> int:
    """Generate `README.md`, `SUBMISSION.md`, and dashboard JSON strictly from artifacts."""
    return _run([_python_exe(), "-m", "aegis.tools.generate_reports", "--mode", "all", *extra_args])


def task_dashboard(extra_args: list[str]) -> int:
    """Refresh static dashboard JSON data from verified evaluation artifacts."""
    return _run(
        [_python_exe(), "-m", "aegis.tools.generate_reports", "--mode", "dashboard", *extra_args]
    )


def _not_implemented(phase: str) -> Callable[[list[str]], int]:
    def _runner(extra_args: list[str]) -> int:
        del extra_args
        sys.stderr.write(f"Target scheduled for {phase}; not yet implemented.\n")
        return 2

    return _runner


TASKS: dict[str, Callable[[list[str]], int]] = {
    "run": task_run,
    "run-local": task_run_local,
    "docker": task_docker,
    "test": task_test,
    "test-docker": task_test_docker,
    "test-full": task_test_full,
    "lint": task_lint,
    "check": task_check,
    "verify": task_verify,
    "verify-docker": task_verify_docker,
    "clean": task_clean,
    "train": task_train,
    "bench": task_bench,
    "stress": task_stress,
    "full": task_full,
    "report": task_report,
    "replay": task_replay,
    "dashboard": task_dashboard,
    "finalize": _not_implemented("Phase P12"),
}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m aegis.tools.tasks <target>`."""
    parser = argparse.ArgumentParser(prog="aegis.tools.tasks")
    parser.add_argument("target", choices=sorted(TASKS))
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    return TASKS[args.target](args.extra)


if __name__ == "__main__":
    raise SystemExit(main())
