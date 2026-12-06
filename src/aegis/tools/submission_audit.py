"""SUBMISSION.md schema and number-provenance validator (`V02`)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import orjson
import yaml

from aegis.tools.generate_reports import LIVE_GATEWAY_SENTENCE
from aegis.tools.verify_checks import ROOT, CheckResult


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
        "1800",
        "2000",
        "2199",
        "3000",
        "3199",
        "0.5%",
        "3%",
        "5%",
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

    cov_path = root / "artifacts" / "coverage.json"
    if cov_path.is_file():
        cov_totals = orjson.loads(cov_path.read_bytes()).get("totals", {})
        if cov_totals:
            covered_l = int(cov_totals.get("covered_lines", 0))
            covered_b = int(cov_totals.get("covered_branches", 0))
            total_l = int(cov_totals.get("num_statements", 0))
            total_b = int(cov_totals.get("num_branches", 0))
            if total_l + total_b > 0:
                comb = 100.0 * (covered_l + covered_b) / (total_l + total_b)
                allowed.update({f"{comb:.2f}", f"{comb:.2f}%"})
            if "percent_branches_covered" in cov_totals:
                br = float(cov_totals["percent_branches_covered"])
                allowed.update({f"{br:.2f}", f"{br:.2f}%"})
    dash_summary = root / "dashboard" / "data" / "summary.json"
    if dash_summary.is_file():
        cov_meta = orjson.loads(dash_summary.read_bytes()).get("meta", {}).get("coverage", {})
        for k in ("combined_line_branch_pct", "branch_only_pct"):
            if k in cov_meta:
                val = float(cov_meta[k])
                allowed.update({f"{val:.2f}", f"{val:.2f}%"})

    total_fills = sum(int(r["total_fills"]) for r in sub["a5_by_scenario"])
    dd_worst = max(float(r["worst_max_dd_pct"]) for r in sub["a5_by_scenario"])
    max_inv = max(int(r["max_abs_inv"]) for r in sub["a5_by_scenario"])
    allowed.update({f"{total_fills:,}", str(total_fills), f"{dd_worst:.4f}%", str(max_inv)})

    def _add_nums(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            allowed.update({str(obj), f"{obj:,}"})
        elif isinstance(obj, float):
            allowed.update(
                {
                    f"{obj:.2f}",
                    f"{obj:.2f}%",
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
    """V02: Validate `SUBMISSION.md` word limit, sections, completeness, and provenance."""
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

    fill_count = text.count("<FILL>") + text.count("</FILL>")
    if fill_count > 0:
        return CheckResult(
            "V02",
            "SUBMISSION.md schema",
            "FAIL",
            f"Incomplete SUBMISSION.md: {fill_count} <FILL> placeholder(s) remaining before P12",
        )
    req_headers = (
        "Candidate Name:",
        "Institution & Roll Identifier:",
        "GitHub Repository Link:",
        "Target Commit Hash:",
    )
    for key in req_headers:
        m = re.search(rf"^{re.escape(key)}\s*(.+)$", text, flags=re.MULTILINE)
        if not m or not m.group(1).strip():
            return CheckResult("V02", "SUBMISSION.md schema", "FAIL", f"Blank field: {key}")
    sec8_body = text.split("## 8.", 1)[1].strip()
    if len(sec8_body) < 20:
        return CheckResult(
            "V02", "SUBMISSION.md schema", "FAIL", "Section 8 AI Assistance Audit Log is incomplete"
        )
    return CheckResult(
        "V02",
        "SUBMISSION.md schema",
        "PASS",
        f"words={words}<=800, 8 sections, provenance and candidate fields verified",
    )
