"""Verification suite (`V01`–`V20`) wired to `make verify`."""

from __future__ import annotations

import argparse
import sys

from aegis.tools.cleanup_audit import run_cleanup_audit
from aegis.tools.verify_checks import (
    ROOT,
    CheckResult,
    check_v01_layout,
    check_v03_pinning,
    check_v05_one_command_run,
    check_v06_determinism,
    check_v07_tests_and_coverage,
    check_v08_lint_types,
    check_v10_stress_adversarial,
    check_v12_artifact_provenance,
    check_v20_benchmarks,
)
from aegis.tools.verify_gates import (
    check_v02_submission_md,
    check_v04_clean_docker_build,
    check_v09_invariant_coverage,
    check_v11_no_hardcoding_leakage,
    check_v13_secrets_and_size,
    check_v15_git_and_deadline,
    check_v16_readme_command,
    check_v17_dashboard_integrity,
    check_v19_docs_present,
)


def check_v14_hygiene_audit() -> CheckResult:
    """V14: Run repository hygiene audit (vulture, deptry, duplicates, line caps, orphans)."""
    res = run_cleanup_audit(ROOT)
    if not res.ok:
        detail = (
            f"vulture={len(res.vulture_findings)}, deptry={len(res.deptry_findings)}, "
            f"dups={len(res.duplicate_files)}, oversized={res.oversized_src_files}, "
            f"orphans={res.orphan_configs}"
        )
        return CheckResult("V14", "Hygiene audit", "FAIL", detail)
    return CheckResult(
        "V14",
        "Hygiene audit",
        "PASS",
        f"0 dead symbols, 0 unused deps, 0 dups, 0 orphan configs ({res.files_scanned} files)",
    )


def run_suite(*, docker_only: bool = False) -> list[CheckResult]:
    """Run all implemented verification gates for the current build phase."""
    if docker_only:
        return [
            check_v04_clean_docker_build(),
            check_v05_one_command_run(),
            check_v06_determinism(),
        ]

    junit_v07 = ROOT / "artifacts" / "junit_v07.xml"
    junit_perf = ROOT / "artifacts" / "junit_v07_perf.xml"
    for p in (junit_v07, junit_perf):
        if p.exists():
            p.unlink()

    v07 = check_v07_tests_and_coverage()
    return [
        check_v01_layout(),
        check_v02_submission_md(),
        check_v03_pinning(),
        check_v04_clean_docker_build(),
        check_v05_one_command_run(),
        check_v06_determinism(),
        v07,
        check_v08_lint_types(),
        check_v09_invariant_coverage(
            junit_xml_paths=[p for p in (junit_v07, junit_perf) if p.is_file()] or None
        ),
        check_v10_stress_adversarial(),
        check_v11_no_hardcoding_leakage(),
        check_v12_artifact_provenance(),
        check_v13_secrets_and_size(),
        check_v14_hygiene_audit(),
        check_v15_git_and_deadline(),
        check_v16_readme_command(),
        check_v17_dashboard_integrity(),
        CheckResult(
            "V18",
            "Tournament adapter",
            "N/A",
            "Out of scope (tournament dropped; ExchangeGateway kept)",
        ),
        check_v19_docs_present(),
        check_v20_benchmarks(),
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
