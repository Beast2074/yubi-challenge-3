"""Repository hygiene audit (`V14`): dead code, unused dependencies, duplicates, and orphans."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import orjson

ROOT = Path(__file__).resolve().parents[3]
MAX_SRC_LINES = 400
REQUIRED_CONFIG_REFS: tuple[str, ...] = (
    "quick.yaml",
    "eval.yaml",
    "risk.yaml",
    "adversaries.yaml",
    "aegis.yaml",
    "baselines.yaml",
    "toxicity_weights.json",
)


@dataclass(frozen=True, slots=True)
class HygieneAuditResult:
    """Structured audit summary returned by `run_cleanup_audit`."""

    ok: bool
    vulture_exit: int
    vulture_findings: list[str]
    deptry_exit: int
    deptry_findings: list[str]
    duplicate_files: list[tuple[str, str]]
    oversized_src_files: list[tuple[str, int]]
    orphan_configs: list[str]
    files_scanned: int


def _run_tool(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)


def _find_duplicate_files(root: Path) -> list[tuple[str, str]]:
    """Return identical-content file pairs inside `src`, `tests`, `configs`, `docs`, `dashboard`."""
    seen_sha: dict[str, str] = {}
    dups: list[tuple[str, str]] = []
    for folder in ("src", "tests", "configs", "docs", "dashboard"):
        base = root / folder
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(root).as_posix()
            raw = p.read_bytes()
            if len(raw) == 0:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            prev = seen_sha.get(digest)
            if prev is not None:
                dups.append((prev, rel))
            else:
                seen_sha[digest] = rel
    return dups


def _find_oversized_src(root: Path) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for p in sorted((root / "src" / "aegis").rglob("*.py")):
        lines = len(p.read_text(encoding="utf-8").splitlines())
        if lines > MAX_SRC_LINES:
            out.append((p.relative_to(root).as_posix(), lines))
    return out


def _find_orphan_configs(root: Path) -> list[str]:
    corpus_parts: list[str] = []
    for folder in ("src", "tests", "docs"):
        base = root / folder
        if base.is_dir():
            for p in base.rglob("*.py"):
                corpus_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    corpus = "\n".join(corpus_parts)
    known_scenarios = {
        "calm.yaml",
        "volatile.yaml",
        "high_informed.yaml",
        "momentum_ignition.yaml",
        "quote_stuffing.yaml",
        "ood_stress.yaml",
        "regime_switching.yaml",
        "toxicity_camouflage.yaml",
    }
    orphans: list[str] = []
    cfg_dir = root / "configs"
    if not cfg_dir.is_dir():
        return orphans
    for p in sorted(cfg_dir.rglob("*")):
        if not p.is_file() or "locks" in p.parts:
            continue
        if p.name in known_scenarios or p.name in REQUIRED_CONFIG_REFS:
            continue
        if p.name not in corpus and p.stem not in corpus:
            orphans.append(p.relative_to(root).as_posix())
    return orphans


def run_cleanup_audit(root: Path = ROOT) -> HygieneAuditResult:
    """Execute vulture, deptry, duplicate check, line-limit check, and config orphan check."""
    py = sys.executable
    v_proc = _run_tool([py, "-m", "vulture", "src/aegis", "--min-confidence", "80"], cwd=root)
    v_lines = [ln.strip() for ln in v_proc.stdout.splitlines() if ln.strip()]

    d_proc = _run_tool([py, "-m", "deptry", "src"], cwd=root)
    d_lines = [
        ln.strip() for ln in (d_proc.stdout + "\n" + d_proc.stderr).splitlines() if "DEP0" in ln
    ]

    dups = _find_duplicate_files(root)
    oversized = _find_oversized_src(root)
    orphans = _find_orphan_configs(root)
    n_files = sum(1 for _ in (root / "src" / "aegis").rglob("*.py"))

    ok = (
        v_proc.returncode == 0
        and d_proc.returncode == 0
        and not dups
        and not oversized
        and not orphans
    )
    return HygieneAuditResult(
        ok=ok,
        vulture_exit=v_proc.returncode,
        vulture_findings=v_lines,
        deptry_exit=d_proc.returncode,
        deptry_findings=d_lines,
        duplicate_files=dups,
        oversized_src_files=oversized,
        orphan_configs=orphans,
        files_scanned=n_files,
    )


def main() -> int:
    """CLI entrypoint."""
    res = run_cleanup_audit(ROOT)
    sys.stdout.write(orjson.dumps(asdict(res), option=orjson.OPT_INDENT_2).decode() + "\n")
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
