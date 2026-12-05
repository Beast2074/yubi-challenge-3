"""Unit tests for Phase P8 reports, dashboard provenance, and verification gates."""

from __future__ import annotations

from pathlib import Path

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


def test_p8_verification_gates_pass() -> None:
    for fn in (
        check_v02_submission_md,
        check_v11_no_hardcoding_leakage,
        check_v13_secrets_and_size,
        check_v17_dashboard_integrity,
        check_v19_docs_present,
    ):
        res = fn(ROOT)
        assert res.status == "PASS", f"{res.check_id} failed: {res.evidence}"


def test_submission_provenance_rejects_invented_metric(tmp_path: Path) -> None:
    sub_orig = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    tampered = sub_orig.replace("`27.41`", "`99999.99`")
    (tmp_path / "artifacts" / "full").mkdir(parents=True)
    (tmp_path / "configs" / "agents").mkdir(parents=True)
    for rel in (
        "artifacts/full/submission_numbers.json",
        "artifacts/full/manifest.json",
        "configs/agents/toxicity_weights.json",
        "configs/risk.yaml",
    ):
        dst = tmp_path / rel
        dst.write_bytes((ROOT / rel).read_bytes())
    (tmp_path / "SUBMISSION.md").write_text(tampered, encoding="utf-8")

    res = check_v02_submission_md(tmp_path)
    assert res.status == "FAIL"
    assert "99999.99" in res.evidence
