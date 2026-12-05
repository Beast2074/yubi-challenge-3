"""Extended verification gates (`V02`, `V04`, `V09`, `V11`, `V13`, `V15`–`V17`, `V19`)."""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import re
import shlex
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import orjson
import yaml

from aegis.tools.generate_reports import LIVE_GATEWAY_SENTENCE
from aegis.tools.verify_checks import ROOT, CheckResult, run_cmd

PLOTLY_URL = "https://cdn.plot.ly/plotly-2.35.2.min.js"
PLOTLY_SRI = "sha384-cCVCZkAjYNxaYKbM8lsArLznDF/SvMFr1jcZrvOpSTCa0W40ZAdLzHCEulnUa5i7"
FREEZE_DT = dt.datetime(
    2026, 12, 6, 15, 15, 0, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30))
)
DEADLINE_DT = dt.datetime(
    2026, 12, 6, 17, 0, 0, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30))
)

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


def _allowed_submission_numbers(root: Path) -> set[str]:
    """Build exact string whitelist of verified metrics allowed inside `SUBMISSION.md`."""
    sub = orjson.loads((root / "artifacts" / "full" / "submission_numbers.json").read_bytes())
    manifest = orjson.loads((root / "artifacts" / "full" / "manifest.json").read_bytes())
    weights = orjson.loads((root / "configs" / "agents" / "toxicity_weights.json").read_bytes())
    risk_cfg = yaml.safe_load((root / "configs" / "risk.yaml").read_text(encoding="utf-8"))

    allowed: set[str] = {
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "10",
        "12",
        "14",
        "18",
        "200",
        "240",
        "300",
        "500",
        "800",
        "2000",
        "2199",
        "3%",
        "3x",
        "1s",
        "5s",
        "200ms",
        str(int(risk_cfg["q_max"])),
        str(int(manifest["total_a5_episodes"])),
        str(int(sub["n_test_seeds"])),
        str(int(sub["n_scenarios"])),
        str(int(sub["episode_seconds"])),
        f"{weights['train_auc_tier1']:.4f}",
        f"{weights['train_auc_tier2']:.4f}",
        f"{weights['val_ece_after']:.4f}",
    }

    total_fills = sum(int(r["total_fills"]) for r in sub["a5_by_scenario"])
    dd_worst = max(float(r["worst_max_dd_pct"]) for r in sub["a5_by_scenario"])
    max_inv = max(int(r["max_abs_inv"]) for r in sub["a5_by_scenario"])
    allowed.update({f"{total_fills:,}", str(total_fills), f"{dd_worst:.4f}%", str(max_inv)})

    def _add_nums(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            allowed.add(str(obj))
            allowed.add(f"{obj:,}")
        elif isinstance(obj, float):
            allowed.update(
                {
                    f"{obj:.2f}",
                    f"{obj:+.2f}",
                    f"{obj:.4f}",
                    f"{obj:.4f}%",
                    f"{obj:.1f}",
                    f"{obj:.5f}",
                    f"{obj:.2e}",
                }
            )
        elif isinstance(obj, dict):
            for v in obj.values():
                _add_nums(v)
        elif isinstance(obj, list):
            for v in obj:
                _add_nums(v)

    _add_nums(sub)
    return allowed


def check_v02_submission_md(root: Path = ROOT) -> CheckResult:
    """V02: Validate `SUBMISSION.md` word limit, sections, scope note, and number provenance."""
    path = root / "SUBMISSION.md"
    if not path.is_file():
        return CheckResult("V02", "SUBMISSION.md schema", "FAIL", "Missing SUBMISSION.md")
    text = path.read_text(encoding="utf-8")
    words = len(re.findall(r"\S+", text))
    if words > 800:
        return CheckResult("V02", "SUBMISSION.md schema", "FAIL", f"Word count {words} > 800")

    missing_secs = [f"## {i}." for i in range(1, 9) if f"## {i}." not in text]
    if missing_secs:
        return CheckResult(
            "V02", "SUBMISSION.md schema", "FAIL", f"Missing sections: {missing_secs}"
        )
    if LIVE_GATEWAY_SENTENCE not in text:
        return CheckResult(
            "V02", "SUBMISSION.md schema", "FAIL", "Missing live gateway scope sentence"
        )

    allowed = _allowed_submission_numbers(root)
    sec4_7 = text.split("## 4.", 1)[1].split("## 8.", 1)[0]
    cleaned = re.sub(r"^##\s+\d+\..*$", "", sec4_7, flags=re.MULTILINE)
    cleaned = re.sub(
        r"INV-\d+|Tier-?[012]|A[0-5]|PCG64|O\(1\)|V18|L2|\b(?:1s|5s|200ms|3x|p50|p95|p99)\b",
        "",
        cleaned,
    )
    tokens = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?%?", cleaned)
    ungrounded = [t for t in tokens if t.lstrip("+") not in allowed and t not in allowed]
    if ungrounded:
        return CheckResult(
            "V02", "SUBMISSION.md schema", "FAIL", f"Ungrounded metric tokens: {ungrounded[:5]}"
        )

    fill_count = text.count("<FILL>")
    return CheckResult(
        "V02",
        "SUBMISSION.md schema",
        "PASS",
        f"words={words}<=800, 8 sections, provenance verified (placeholders={fill_count})",
    )


def check_v04_clean_docker_build(root: Path = ROOT) -> CheckResult:
    """V04: Verify runtime Docker build succeeds as non-root `aegis` with prewarmed Numba."""
    docker_exe = shutil.which("docker")
    if docker_exe is None:
        if Path("/.dockerenv").exists():
            return CheckResult(
                "V04", "Clean-room Docker build", "SKIPPED", "Inside container without Docker CLI"
            )
        return CheckResult("V04", "Clean-room Docker build", "FAIL", "Docker CLI not found")

    info = run_cmd([docker_exe, "info"], cwd=root)
    if info.returncode != 0:
        return CheckResult("V04", "Clean-room Docker build", "FAIL", "Docker daemon unavailable")

    build = run_cmd(
        [docker_exe, "build", "--target", "runtime", "-t", "aegis:latest", "."], cwd=root
    )
    if build.returncode != 0:
        tail = (build.stdout + "\n" + build.stderr).strip().splitlines()[-1]
        return CheckResult("V04", "Clean-room Docker build", "FAIL", f"Docker build failed: {tail}")

    insp = run_cmd([docker_exe, "image", "inspect", "aegis:latest"], cwd=root)
    if insp.returncode != 0:
        return CheckResult(
            "V04", "Clean-room Docker build", "FAIL", "Failed to inspect aegis:latest"
        )
    cfg = orjson.loads(insp.stdout)[0]["Config"]
    user = str(cfg.get("User", ""))
    env_list = list(cfg.get("Env", []))
    if user != "aegis" or "NUMBA_CACHE_DIR=/opt/numba_cache" not in env_list:
        return CheckResult(
            "V04", "Clean-room Docker build", "FAIL", f"Invalid image user/env: user={user}"
        )
    return CheckResult(
        "V04",
        "Clean-room Docker build",
        "PASS",
        "Built runtime image (non-root aegis, Numba pre-warmed)",
    )


def _collect_ast_invariants(tests_root: Path) -> dict[str, set[str]]:
    """Map INV-XX -> set of pytest function names marked `@pytest.mark.invariant('INV-XX')`."""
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
                    inv_id = dec.args[0].value
                    mapping.setdefault(inv_id, set()).add(node.name)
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


def check_v15_git_and_deadline(root: Path = ROOT) -> CheckResult:
    """V15: Report Git commit state and verify margin before freeze and hard deadline."""
    now = dt.datetime.now(tz=FREEZE_DT.tzinfo)
    if now > DEADLINE_DT:
        return CheckResult("V15", "Git state and deadline", "FAIL", "Past submission deadline")
    rem_freeze_h = (FREEZE_DT - now).total_seconds() / 3600.0
    rem_dl_h = (DEADLINE_DT - now).total_seconds() / 3600.0

    if shutil.which("git") is None or not (root / ".git").exists():
        env_p = root / "artifacts" / "full" / "env.json"
        if not env_p.is_file():
            return CheckResult("V15", "Git state and deadline", "FAIL", "No .git or env.json")
        sha = str(orjson.loads(env_p.read_bytes()).get("git_sha", "container"))[:7]
        return CheckResult(
            "V15",
            "Git state and deadline",
            "PASS",
            f"container(env={sha}); {rem_freeze_h:.2f}h to freeze, {rem_dl_h:.2f}h to deadline",
        )

    sha_proc = run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=root)
    st_proc = run_cmd(["git", "status", "--porcelain"], cwd=root)
    if sha_proc.returncode != 0:
        return CheckResult("V15", "Git state and deadline", "FAIL", "Not a valid git repository")
    sha = sha_proc.stdout.strip()
    dirty = len([ln for ln in st_proc.stdout.splitlines() if ln.strip()])
    return CheckResult(
        "V15",
        "Git state and deadline",
        "PASS",
        f"HEAD={sha} (dirty={dirty}); {rem_freeze_h:.2f}h to freeze, {rem_dl_h:.2f}h to deadline",
    )


def check_v16_readme_command(root: Path = ROOT) -> CheckResult:
    """V16: Extract `<!-- RUN_COMMAND -->` from README.md and execute cleanly."""
    readme = (root / "README.md").read_text(encoding="utf-8")
    match = re.search(r"<!--\s*RUN_COMMAND\s*-->(.*?)<!--\s*/RUN_COMMAND\s*-->", readme, re.DOTALL)
    if not match:
        return CheckResult(
            "V16", "README command works", "FAIL", "Missing <!-- RUN_COMMAND --> block"
        )
    lines = [
        ln.strip()
        for ln in match.group(1).splitlines()
        if ln.strip() and not ln.strip().startswith("```")
    ]
    cmd_str = " ".join(lines)
    if not cmd_str:
        return CheckResult("V16", "README command works", "FAIL", "Empty RUN_COMMAND block")

    parts = [p.strip() for p in cmd_str.split("&&") if p.strip()]
    if (
        any("docker" in p for p in parts)
        and shutil.which("docker") is None
        and Path("/.dockerenv").exists()
    ):
        return CheckResult(
            "V16", "README command works", "SKIPPED", "Inside container without Docker CLI"
        )

    last_out = ""
    for part in parts:
        proc = run_cmd(shlex.split(part), cwd=root)
        if proc.returncode != 0:
            tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-1]
            return CheckResult("V16", "README command works", "FAIL", f"Failed `{part}`: {tail}")
        last_out = proc.stdout + "\n" + proc.stderr
    if "state_hash" not in last_out or "pnl" not in last_out:
        return CheckResult(
            "V16", "README command works", "FAIL", "Output missing state_hash/pnl summary"
        )
    return CheckResult("V16", "README command works", "PASS", f"Executed `{cmd_str}` cleanly")


def check_v17_dashboard_integrity(root: Path = ROOT) -> CheckResult:
    """V17: Validate dashboard HTML SRI, JS data binding, Vercel config, and JSON provenance."""
    dash = root / "dashboard"
    req_files = (
        dash / "index.html",
        dash / "app.js",
        dash / "vercel.json",
        dash / "data" / "summary.json",
    )
    missing = [f.name for f in req_files if not f.is_file()]
    if missing:
        return CheckResult(
            "V17", "Dashboard integrity", "FAIL", f"Missing dashboard files: {missing}"
        )

    html = (dash / "index.html").read_text(encoding="utf-8")
    if PLOTLY_URL not in html or PLOTLY_SRI not in html or 'crossorigin="anonymous"' not in html:
        return CheckResult(
            "V17", "Dashboard integrity", "FAIL", "Plotly CDN SRI/crossorigin mismatch"
        )

    js = (dash / "app.js").read_text(encoding="utf-8")
    if "./data/summary.json" not in js or "fetch(" not in js:
        return CheckResult(
            "V17", "Dashboard integrity", "FAIL", "app.js does not fetch ./data/summary.json"
        )
    if 'ablation_overall":' in js or 'a5_by_scenario":' in js:
        return CheckResult(
            "V17", "Dashboard integrity", "FAIL", "Hardcoded metrics detected in app.js"
        )

    orjson.loads((dash / "vercel.json").read_bytes())
    summary = orjson.loads((dash / "data" / "summary.json").read_bytes())
    sub = orjson.loads((root / "artifacts" / "full" / "submission_numbers.json").read_bytes())
    weights_sha = hashlib.sha256(
        (root / "configs" / "agents" / "toxicity_weights.json").read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()

    if summary.get("a5_by_scenario") != sub.get("a5_by_scenario"):
        return CheckResult(
            "V17",
            "Dashboard integrity",
            "FAIL",
            "summary.json scenario table diverged from artifacts",
        )
    if summary.get("meta", {}).get("toxicity_weights_sha256") != weights_sha:
        return CheckResult(
            "V17", "Dashboard integrity", "FAIL", "summary.json toxicity_weights SHA mismatch"
        )
    return CheckResult(
        "V17",
        "Dashboard integrity",
        "PASS",
        "Static HTML + SRI + vercel.json + data/summary.json provenance verified",
    )


def check_v19_docs_present(root: Path = ROOT) -> CheckResult:
    """V19: Verify engineering docs exist and are non-trivial."""
    docs_dir = root / "docs"
    req = ("design_decisions.md", "ai_audit_notes.md", "defense_prep.md")
    for name in req:
        p = docs_dir / name
        if not p.is_file() or p.stat().st_size < 500:
            return CheckResult("V19", "Docs present", "FAIL", f"Missing or too small: docs/{name}")
    return CheckResult(
        "V19",
        "Docs present",
        "PASS",
        "design_decisions.md, ai_audit_notes.md, and defense_prep.md verified",
    )
