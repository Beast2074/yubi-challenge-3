"""Extended verification gates (`V02`, `V04`, `V09`, `V11`, `V13`, `V15`–`V17`, `V19`)."""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import shlex
import shutil
import tempfile
from pathlib import Path

import orjson

from aegis.tools.submission_audit import check_v02_submission_md
from aegis.tools.verify_ast_gates import (
    _collect_ast_invariants,
    check_v09_invariant_coverage,
    check_v11_no_hardcoding_leakage,
    check_v13_secrets_and_size,
)
from aegis.tools.verify_checks import ROOT, CheckResult, run_cmd, tail_line

__all__ = [
    "_collect_ast_invariants",
    "check_v02_submission_md",
    "check_v04_clean_docker_build",
    "check_v09_invariant_coverage",
    "check_v11_no_hardcoding_leakage",
    "check_v13_secrets_and_size",
    "check_v15_git_and_deadline",
    "check_v16_readme_command",
    "check_v17_dashboard_integrity",
    "check_v19_docs_present",
]

PLOTLY_URL = "https://cdn.plot.ly/plotly-2.35.2.min.js"
PLOTLY_SRI = "sha384-cCVCZkAjYNxaYKbM8lsArLznDF/SvMFr1jcZrvOpSTCa0W40ZAdLzHCEulnUa5i7"
FREEZE_DT = dt.datetime(
    2026, 12, 6, 15, 15, 0, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30))
)
DEADLINE_DT = dt.datetime(
    2026, 12, 6, 17, 0, 0, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30))
)


def _fresh_clone(root: Path, dst_parent: Path) -> Path | None:
    """Create a fresh shallow clone of `root` in `dst_parent/clone`."""
    git_exe = shutil.which("git")
    if git_exe is None or not (root / ".git").exists():
        return None
    clone_dir = dst_parent / "clone"
    proc = run_cmd([git_exe, "clone", "--quiet", str(root), str(clone_dir)], cwd=root)
    return clone_dir if proc.returncode == 0 else None


def check_v04_clean_docker_build(root: Path = ROOT) -> CheckResult:
    """V04: Clone fresh repo, cold `docker build --no-cache`, verify non-root `aegis` & Numba."""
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

    with tempfile.TemporaryDirectory() as tmp_dir:
        build_dir = _fresh_clone(root, Path(tmp_dir))
        if build_dir is None:
            return CheckResult("V04", "Clean-room Docker build", "FAIL", "Fresh git clone failed")

        build = run_cmd(
            [docker_exe, "build", "--no-cache", "--target", "runtime", "-t", "aegis:latest", "."],
            cwd=build_dir,
        )
        if build.returncode != 0:
            return CheckResult(
                "V04",
                "Clean-room Docker build",
                "FAIL",
                f"Docker build failed: {tail_line(build)}",
            )

        insp = run_cmd([docker_exe, "image", "inspect", "aegis:latest"], cwd=build_dir)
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
        "Fresh clone + cold --no-cache build verified (non-root aegis, Numba pre-warmed)",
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
    """V16: Extract `<!-- RUN_COMMAND -->` from README.md and run cleanly from a fresh clone."""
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

    with tempfile.TemporaryDirectory() as tmp_dir:
        exec_dir = root
        if (root / ".git").exists():
            cloned = _fresh_clone(root, Path(tmp_dir))
            if cloned is None:
                return CheckResult("V16", "README command works", "FAIL", "Fresh git clone failed")
            exec_dir = cloned

        last_out = ""
        for part in parts:
            proc = run_cmd(shlex.split(part), cwd=exec_dir)
            if proc.returncode != 0:
                return CheckResult(
                    "V16", "README command works", "FAIL", f"Failed `{part}`: {tail_line(proc)}"
                )
            last_out = proc.stdout + "\n" + proc.stderr
        if "state_hash" not in last_out or "pnl" not in last_out:
            return CheckResult(
                "V16", "README command works", "FAIL", "Output missing state_hash/pnl summary"
            )
    return CheckResult(
        "V16", "README command works", "PASS", f"Executed `{cmd_str}` from fresh clone"
    )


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
    dists = summary.get("scenario_distributions", {})
    if len(dists) != 8 or any(len(v.get("pnl", [])) < 200 for v in dists.values()):
        return CheckResult(
            "V17",
            "Dashboard integrity",
            "FAIL",
            "summary.json missing 8x200 scenario distributions",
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
