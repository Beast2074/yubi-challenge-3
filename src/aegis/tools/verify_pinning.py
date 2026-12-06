"""Pinned dependency, lockfile hash, and Dockerfile validation helpers for `V03`."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path


def _run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def find_uv_cmd(root: Path) -> list[str] | None:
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
    probe = _run_cmd([sys.executable, "-m", "uv", "--version"], cwd=root)
    if probe.returncode == 0:
        return [sys.executable, "-m", "uv"]
    return None


def validate_exact_pins(deps: list[str], section: str) -> list[str]:
    """Validate every dependency uses exact `==` pinning and omits dropped libraries."""
    errors: list[str] = []
    exact_re = re.compile(r"^[A-Za-z0-9._-]+(\[[A-Za-z0-9._,-]+\])?==[^\s;<>~!]+(\s*;.*)?$")
    for dep in deps:
        low = dep.lower()
        if "websockets" in low or "lightgbm" in low:
            errors.append(f"{section}: forbidden dropped dependency {dep!r}")
        if not exact_re.match(dep.strip()):
            errors.append(f"{section}: non-exact pin {dep!r}")
    return errors


def validate_hashed_lock(path: Path, *, root: Path) -> list[str]:
    """Validate sha256-hashed requirements lockfiles cleanly."""
    if not path.is_file():
        return [f"Missing lockfile: {path.relative_to(root).as_posix()}"]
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


def validate_dockerfile(path: Path) -> list[str]:
    """Validate base Python pin, zero apt-get usage, and hashed binary pip installs."""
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
