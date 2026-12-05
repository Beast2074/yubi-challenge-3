"""Verification suite (`V01`–`V20`) wired to `make verify`."""

from __future__ import annotations

import argparse
import sys

from aegis.tools.verify_checks import (
    CheckResult,
    check_v01_layout,
    check_v03_pinning,
    check_v06_determinism,
    check_v08_lint_types,
)


def run_suite(*, docker_only: bool = False) -> list[CheckResult]:
    """Run all implemented verification gates for the current build phase."""
    if docker_only:
        return [
            CheckResult("V04", "Clean-room Docker build", "SKIPPED", "Automated in P8/P10"),
            CheckResult("V05", "One-command run", "SKIPPED", "Added in P4/P7"),
            check_v06_determinism(),
        ]

    return [
        check_v01_layout(),
        CheckResult("V02", "SUBMISSION.md schema", "SKIPPED", "Added in P8"),
        check_v03_pinning(),
        CheckResult("V04", "Clean-room Docker build", "SKIPPED", "Automated in P8/P10"),
        CheckResult("V05", "One-command run", "SKIPPED", "Added in P4/P7"),
        check_v06_determinism(),
        CheckResult("V07", "Test suite & coverage", "SKIPPED", "Coverage gate added in P7/P8"),
        check_v08_lint_types(),
        CheckResult(
            "V09",
            "Invariant coverage",
            "SKIPPED",
            "Full INV-01..14 gate in P8 (7/14 passing: INV-03,04,05,09,10,11,13)",
        ),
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
