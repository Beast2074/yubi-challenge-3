"""AST boundary, invariant coverage, and secret/size checks (`V09`, `V11`, `V13`)."""

from __future__ import annotations

import ast
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from aegis.tools.verify_checks import ROOT, CheckResult, run_cmd

FORBIDDEN_RUNTIME_IMPORTS = frozenset(
    {
        "aegis.world",
        "aegis.agents",
        "aegis.eval",
        "sklearn",
        "scipy",
        "optuna",
        "torch",
        "lightgbm",
        "websockets",
    }
)
FORBIDDEN_CLOCK_CALLS = frozenset(
    {
        "time.time",
        "time.monotonic",
        "time.perf_counter",
        "time.time_ns",
        "time.monotonic_ns",
        "datetime.now",
        "datetime.utcnow",
    }
)
SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA|EC|OPENSSH|PRIVATE) KEY-----"),
    re.compile(r"xox[baprs]-[0-9A-Za-z-]{10,}"),
)


def _collect_ast_invariants(tests_root: Path) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for py_file in tests_root.rglob("test_*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "invariant"
                    and dec.args
                    and isinstance(dec.args[0], ast.Constant)
                    and isinstance(dec.args[0].value, str)
                ):
                    mapping.setdefault(dec.args[0].value, set()).add(node.name)
    return mapping


def check_v09_invariant_coverage(
    root: Path = ROOT, junit_xml_paths: list[Path] | None = None
) -> CheckResult:
    """V09: Verify all INV-01..INV-14 markers are collected and pass without skip/failure."""
    inv_map = _collect_ast_invariants(root / "tests")
    expected = [f"INV-{i:02d}" for i in range(1, 15)]
    missing = [inv for inv in expected if not inv_map.get(inv)]
    if missing:
        return CheckResult("V09", "Invariant coverage", "FAIL", f"Missing markers: {missing}")

    xml_paths = [p for p in (junit_xml_paths or []) if p.is_file()]
    if not xml_paths:
        xml_path = root / "artifacts" / "junit_v09.xml"
        proc = run_cmd(
            [sys.executable, "-m", "pytest", "-q", "-m", "invariant", f"--junitxml={xml_path}"],
            cwd=root,
        )
        if proc.returncode != 0:
            return CheckResult("V09", "Invariant coverage", "FAIL", "Invariant pytest run failed")
        xml_paths = [xml_path]

    passed_names: set[str] = set()
    failed_names: list[str] = []
    for xp in xml_paths:
        tree = ET.parse(xp)
        for case in tree.getroot().iter("testcase"):
            raw_name = case.attrib.get("name", "")
            base_name = raw_name.split("[", 1)[0]
            bad = (
                case.find("failure") is not None
                or case.find("error") is not None
                or case.find("skipped") is not None
            )
            if bad:
                failed_names.append(raw_name)
            else:
                passed_names.add(base_name)

    uncovered = [inv for inv in expected if not any(fn in passed_names for fn in inv_map[inv])]
    failed_invs = [fn for inv in expected for fn in inv_map[inv] if fn in failed_names]
    if uncovered or failed_invs:
        return CheckResult(
            "V09", "Invariant coverage", "FAIL", f"Uncovered={uncovered}, failed={failed_invs}"
        )
    total_tests = sum(len(v) for v in inv_map.values())
    return CheckResult(
        "V09",
        "Invariant coverage",
        "PASS",
        f"14/14 invariants covered & passing ({total_tests} test functions)",
    )


def _extract_attr_chain(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def check_v11_no_hardcoding_leakage(root: Path = ROOT) -> CheckResult:
    """V11: AST boundary checks for runtime imports, wall-clock calls, prints, and seed leakage."""
    runtime_dirs = (
        root / "src" / "aegis" / "core",
        root / "src" / "aegis" / "strategy",
        root / "src" / "aegis" / "risk",
        root / "src" / "aegis" / "oms",
        root / "src" / "aegis" / "gateway",
    )
    runtime_files = [p for d in runtime_dirs for p in d.rglob("*.py")] + [
        root / "src" / "aegis" / "toxicity" / "model.py"
    ]
    violations: list[str] = []

    for path in runtime_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(
                        alias.name == b or alias.name.startswith(f"{b}.")
                        for b in FORBIDDEN_RUNTIME_IMPORTS
                    ):
                        violations.append(f"{path.name}: import {alias.name}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and any(
                    node.module == b or node.module.startswith(f"{b}.")
                    for b in FORBIDDEN_RUNTIME_IMPORTS
                )
            ):
                violations.append(f"{path.name}: from {node.module}")

    sim_dirs = (
        root / "src" / "aegis" / "exchange",
        root / "src" / "aegis" / "world",
        root / "src" / "aegis" / "strategy",
        root / "src" / "aegis" / "risk",
        root / "src" / "aegis" / "oms",
    )
    sim_files = [p for d in sim_dirs for p in d.rglob("*.py")] + [
        root / "src" / "aegis" / "toxicity" / "model.py"
    ]
    for path in sim_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                chain = _extract_attr_chain(node.func)
                if chain in FORBIDDEN_CLOCK_CALLS:
                    violations.append(f"{path.name}: clock {chain}")

    for path in (root / "src" / "aegis").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                violations.append(f"{path.name}: bare print()")

    trainer_txt = (root / "src" / "aegis" / "toxicity" / "trainer.py").read_text(encoding="utf-8")
    if (
        "seeds_test" in trainer_txt
        and "assert" not in trainer_txt
        and "ValueError" not in trainer_txt
    ):
        violations.append("trainer.py missing seed-split rejection guard")

    if violations:
        return CheckResult(
            "V11", "No hardcoding / leakage", "FAIL", f"Violations: {violations[:3]}"
        )
    return CheckResult(
        "V11",
        "No hardcoding / leakage",
        "PASS",
        "AST boundaries clean (0 forbidden imports/clocks/prints; train/test isolated)",
    )


def check_v13_secrets_and_size(root: Path = ROOT) -> CheckResult:
    """V13: Scan repository files for leaked credentials and oversized artifacts."""
    files: list[Path] = []
    if shutil.which("git") is not None and (root / ".git").exists():
        proc = run_cmd(["git", "ls-files"], cwd=root)
        files = [root / line.strip() for line in proc.stdout.splitlines() if line.strip()]
    elif not (root / ".git").exists():
        skip_parts = frozenset({".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache"})
        files = [
            p
            for p in root.rglob("*")
            if p.is_file() and not any(part in skip_parts for part in p.parts)
        ]
    if not files:
        return CheckResult("V13", "Secrets and size", "FAIL", "No tracked files found")

    total_bytes = 0
    for fpath in files:
        if not fpath.is_file():
            continue
        size = fpath.stat().st_size
        total_bytes += size
        if size > 5 * 1024 * 1024:
            return CheckResult("V13", "Secrets and size", "FAIL", f"File >5MiB: {fpath.name}")
        if fpath.suffix in {".py", ".md", ".yaml", ".yml", ".json", ".js", ".html", ".toml"}:
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
            for pat in SECRET_PATTERNS:
                if pat.search(txt):
                    return CheckResult(
                        "V13", "Secrets and size", "FAIL", f"Secret pattern in {fpath.name}"
                    )

    if total_bytes > 25 * 1024 * 1024:
        return CheckResult(
            "V13", "Secrets and size", "FAIL", f"Repo >25MiB ({total_bytes / 1e6:.1f} MB)"
        )
    return CheckResult(
        "V13",
        "Secrets and size",
        "PASS",
        f"0 secrets; {len(files)} tracked files total {total_bytes / (1024 * 1024):.2f} MiB",
    )
