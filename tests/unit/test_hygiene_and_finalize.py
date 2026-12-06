"""Tests for Phase P11 repository hygiene (`cleanup_audit`, `V14`) and `finalize.py`."""

from __future__ import annotations

from pathlib import Path

import pytest

from aegis.tools.cleanup_audit import run_cleanup_audit
from aegis.tools.finalize import populate_submission_fields
from aegis.tools.verify import check_v14_hygiene_audit

ROOT = Path(__file__).resolve().parents[2]


def test_cleanup_audit_and_v14_pass() -> None:
    res = run_cleanup_audit(ROOT)
    assert res.ok is True, f"Hygiene findings: {res}"
    assert res.vulture_exit == 0
    assert res.deptry_exit == 0
    assert res.duplicate_files == []
    assert res.oversized_src_files == []
    assert res.orphan_configs == []

    v14 = check_v14_hygiene_audit()
    assert v14.status == "PASS", v14.evidence


def test_finalize_populates_submission_within_word_budget() -> None:
    sub_orig = (ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    pre_p12 = (
        sub_orig.split("## 8.", 1)[0]
        .replace(sub_orig.splitlines()[2], "Candidate Name: <FILL>")
        .replace(sub_orig.splitlines()[3], "Institution & Roll Identifier: <FILL>")
        .replace(sub_orig.splitlines()[4], "GitHub Repository Link: <FILL>")
        .replace(sub_orig.splitlines()[5], "Target Commit Hash: <FILL>")
        + "## 8. AI Assistance Audit Log\n\n<FILL>Pending AI audit summary.</FILL>\n"
    )
    filled = populate_submission_fields(
        pre_p12,
        name="Ada Lovelace",
        college="IIT Madras",
        roll="CS22B001",
        repo_url="https://github.com/example/aegis-mm",
        commit_sha="ff84b9cdcf3d",
        ai_summary=(
            "Three subtle defects were caught via automated invariants and clean-room Docker tests "
            "(see docs/ai_audit_notes.md): unjournaled zero-fill accounts, synchronous callback "
            "masking, and OrderFSM O(N) churn."
        ),
    )
    assert "<FILL>" not in filled
    assert "</FILL>" not in filled
    assert "Ada Lovelace" in filled
    assert len(filled.split()) <= 800

    with pytest.raises(ValueError, match="> 800"):
        populate_submission_fields(
            pre_p12,
            name="A",
            college="B",
            roll="C",
            repo_url="D",
            commit_sha="E",
            ai_summary="word " * 800,
        )
