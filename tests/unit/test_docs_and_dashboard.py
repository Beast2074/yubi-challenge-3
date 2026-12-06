"""Unit tests for Phase P8/P11 reports, dashboard provenance, and verification gates."""

from __future__ import annotations

from pathlib import Path

from aegis.tools.finalize import populate_submission_fields
from aegis.tools.generate_reports import (
    LIVE_GATEWAY_SENTENCE,
    build_dashboard_summary,
    render_readme,
    render_submission,
)
from aegis.tools.verify_gates import (
    check_v02_submission_md,
    check_v11_no_hardcoding_leakage,
    check_v13_secrets_and_size,
    check_v17_dashboard_integrity,
    check_v19_docs_present,
)

ROOT = Path(__file__).resolve().parents[2]


def _copy_report_inputs(dst_root: Path) -> None:
    (dst_root / "artifacts" / "full").mkdir(parents=True)
    (dst_root / "configs" / "agents").mkdir(parents=True)
    for rel in (
        "artifacts/full/submission_numbers.json",
        "artifacts/full/manifest.json",
        "configs/agents/toxicity_weights.json",
        "configs/risk.yaml",
    ):
        (dst_root / rel).write_bytes((ROOT / rel).read_bytes())
    if (ROOT / "artifacts" / "coverage.json").is_file():
        (dst_root / "artifacts" / "coverage.json").write_bytes(
            (ROOT / "artifacts" / "coverage.json").read_bytes()
        )
    if (ROOT / "dashboard" / "data" / "summary.json").is_file():
        (dst_root / "dashboard" / "data").mkdir(parents=True, exist_ok=True)
        (dst_root / "dashboard" / "data" / "summary.json").write_bytes(
            (ROOT / "dashboard" / "data" / "summary.json").read_bytes()
        )


def test_generated_reports_and_dashboard_provenance() -> None:
    summary = build_dashboard_summary(root=ROOT)
    readme = render_readme(summary, root=ROOT)
    submission = render_submission(summary, root=ROOT)

    assert "<!-- RUN_COMMAND -->" in readme
    assert "```mermaid" in readme
    assert LIVE_GATEWAY_SENTENCE in readme
    assert LIVE_GATEWAY_SENTENCE in submission
    assert len(submission.split()) <= 800
    assert summary["kpis"]["total_a5_episodes"] == 1600
    assert summary["kpis"]["max_observed_abs_inv"] <= 50
    assert len(summary["scenario_distributions"]) == 8


def test_v02_fails_with_fill_placeholders_and_passes_when_populated(tmp_path: Path) -> None:
    _copy_report_inputs(tmp_path)
    sub_orig = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    # Build a synthetic pre-P12 copy with <FILL> placeholders independent of repo P12 state
    pre_p12 = (
        sub_orig.split("## 8.", 1)[0]
        .replace(sub_orig.splitlines()[2], "Candidate Name: <FILL>")
        .replace(sub_orig.splitlines()[3], "Institution & Roll Identifier: <FILL>")
        .replace(sub_orig.splitlines()[4], "GitHub Repository Link: <FILL>")
        .replace(sub_orig.splitlines()[5], "Target Commit Hash: <FILL>")
        + "## 8. AI Assistance Audit Log\n\n<FILL>Pending AI audit summary.</FILL>\n"
    )
    (tmp_path / "SUBMISSION.md").write_text(pre_p12, encoding="utf-8")
    v02_pre = check_v02_submission_md(tmp_path)
    assert v02_pre.status == "FAIL"
    assert "<FILL>" in v02_pre.evidence

    # Once candidate fields & Section 8 are filled, V02 PASSES
    filled = populate_submission_fields(
        pre_p12,
        name="Ada Lovelace",
        college="IIT Madras",
        roll="CS22B001",
        repo_url="https://github.com/example/aegis-mm",
        commit_sha="a5e5dc523570",
        ai_summary="Verified audit fixes via automated invariants and clean-room Docker tests.",
    )
    (tmp_path / "SUBMISSION.md").write_text(filled, encoding="utf-8")
    assert check_v02_submission_md(tmp_path).status == "PASS"


def test_p8_structural_gates_pass() -> None:
    for fn in (
        check_v11_no_hardcoding_leakage,
        check_v13_secrets_and_size,
        check_v17_dashboard_integrity,
        check_v19_docs_present,
    ):
        res = fn(ROOT)
        assert res.status == "PASS", f"{res.check_id} failed: {res.evidence}"


def test_submission_provenance_rejects_invented_metric(tmp_path: Path) -> None:
    _copy_report_inputs(tmp_path)
    sub_orig = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    filled = populate_submission_fields(
        sub_orig,
        name="Ada Lovelace",
        college="IIT Madras",
        roll="CS22B001",
        repo_url="https://github.com/example/aegis-mm",
        commit_sha="a5e5dc523570",
        ai_summary="Verified audit fixes via automated invariants and clean-room Docker tests.",
    )
    tampered = filled.replace("`1600`", "`99999`")
    (tmp_path / "SUBMISSION.md").write_text(tampered, encoding="utf-8")

    res = check_v02_submission_md(tmp_path)
    assert res.status == "FAIL"
    assert "99999" in res.evidence
