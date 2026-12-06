"""Artifact, stress, and benchmark verification helpers (`V10`, `V12`, `V20`)."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import orjson
import yaml

from aegis.tools.verify_checks import CheckResult


def run_v10_stress_adversarial(
    root: Path,
    cmd_runner: Callable[[list[str]], subprocess.CompletedProcess[str]],
) -> CheckResult:
    """V10: Verify 3x stress summary invariants and run adversarial pytest checks."""
    stress_file = root / "artifacts" / "full" / "stress_summary.json"
    if not stress_file.is_file():
        return CheckResult(
            "V10", "Stress and adversarial", "FAIL", "Missing artifacts/full/stress_summary.json"
        )
    st = orjson.loads(stress_file.read_bytes())
    if not st.get("invariant_inv01_ok") or int(st.get("episodes_run", 0)) < 30:
        return CheckResult("V10", "Stress and adversarial", "FAIL", f"Stress gate invalid: {st}")
    proc = cmd_runner([sys.executable, "-m", "pytest", "tests/adversarial", "-q"])
    if proc.returncode != 0:
        return CheckResult("V10", "Stress and adversarial", "FAIL", proc.stderr.strip()[:200])
    return CheckResult(
        "V10",
        "Stress and adversarial",
        "PASS",
        (
            f"3x stress max|inv|={st['max_observed_abs_inventory']}<={st['q_max']}; "
            "adversarial suite passed"
        ),
    )


def run_v12_artifact_provenance(root: Path) -> CheckResult:
    """V12: Verify full artifact freshness, manifest, weights hash, 1800s spec, and test splits."""
    from aegis.core.hashing import compute_code_config_sha256

    full_dir = root / "artifacts" / "full"
    req_files = (
        "env.json",
        "manifest.json",
        "results.json",
        "ablation.json",
        "league.json",
        "submission_numbers.json",
        "stress_summary.json",
    )
    missing = [f for f in req_files if not (full_dir / f).is_file()]
    if missing:
        return CheckResult(
            "V12", "Artifact provenance", "FAIL", f"Missing artifacts/full/{missing}"
        )

    manifest = orjson.loads((full_dir / "manifest.json").read_bytes())
    expected_code_sha = compute_code_config_sha256(root)
    if manifest.get("code_config_sha256") != expected_code_sha:
        return CheckResult(
            "V12",
            "Artifact provenance",
            "FAIL",
            "Stale artifacts/full: code_config_sha256 does not match current src/configs",
        )
    if (
        int(manifest.get("episode_seconds", 0)) != 1800
        or int(manifest.get("n_main_seeds", 0)) != 200
        or int(manifest.get("n_scenarios", 0)) != 8
    ):
        return CheckResult(
            "V12",
            "Artifact provenance",
            "FAIL",
            f"Manifest does not match 200x8x1800s spec: {manifest}",
        )

    w_path = root / "configs" / "agents" / "toxicity_weights.json"
    actual_w = (
        hashlib.sha256(w_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if w_path.is_file()
        else "missing"
    )
    if manifest.get("toxicity_weights_sha256") != actual_w:
        return CheckResult(
            "V12", "Artifact provenance", "FAIL", "toxicity_weights SHA-256 mismatch"
        )

    eval_path = root / "configs" / "eval.yaml"
    if eval_path.is_file():
        ev_raw = yaml.safe_load(eval_path.read_text(encoding="utf-8"))
        seed_lo, seed_hi = int(ev_raw["seeds_test"][0]), int(ev_raw["seeds_test"][1])
    else:
        seed_lo, seed_hi = 3000, 3199

    results = orjson.loads((full_dir / "results.json").read_bytes())
    ablation = orjson.loads((full_dir / "ablation.json").read_bytes())
    if len(results) < 1600 or len(ablation) < 1440:
        return CheckResult(
            "V12",
            "Artifact provenance",
            "FAIL",
            f"Expected >=1600 A5 & >=1440 ablation episodes, got {len(results)} / {len(ablation)}",
        )
    bad_seeds = [r["seed"] for r in results if not (seed_lo <= int(r["seed"]) <= seed_hi)]
    if bad_seeds:
        return CheckResult(
            "V12", "Artifact provenance", "FAIL", f"Non-test seeds in full results: {bad_seeds[:5]}"
        )
    return CheckResult(
        "V12",
        "Artifact provenance",
        "PASS",
        f"{len(results)}x1800s test episodes verified in [{seed_lo},{seed_hi}]; provenance fresh",
    )


def run_v20_benchmarks(root: Path) -> CheckResult:
    """V20: Verify full benchmarks, toxicity test/OOD AUC+ECE, INV-14 SLA, league, and replay."""
    sub_path = root / "artifacts" / "full" / "submission_numbers.json"
    if not sub_path.is_file():
        return CheckResult("V20", "Benchmarks produced", "FAIL", "Missing submission_numbers.json")
    sub = orjson.loads(sub_path.read_bytes())
    lat = sub.get("latency_bench", {})
    rep = sub.get("replay_audit", {})
    tox = sub.get("toxicity_eval", {})
    if (
        len(sub.get("a5_by_scenario", [])) != 8
        or len(sub.get("scenario_ci_95", [])) != 8
        or len(sub.get("ablation_overall", [])) != 6
        or not sub.get("league_standings")
    ):
        return CheckResult("V20", "Benchmarks produced", "FAIL", "Incomplete benchmark tables")
    if not {"test_id_auc", "test_id_ece", "test_ood_auc", "test_ood_ece"}.issubset(tox.keys()):
        return CheckResult("V20", "Benchmarks produced", "FAIL", "Missing toxicity test/OOD eval")
    if (
        float(lat.get("policy_step_p99_us", 9999)) >= 500.0
        or float(lat.get("arena_full_events_per_s", 0)) < 20_000
    ):
        return CheckResult("V20", "Benchmarks produced", "FAIL", f"INV-14 SLA failed: {lat}")
    if not rep.get("exact_deterministic") or not rep.get("conservative_le_exact"):
        return CheckResult("V20", "Benchmarks produced", "FAIL", f"Replay audit failed: {rep}")
    return CheckResult(
        "V20",
        "Benchmarks produced",
        "PASS",
        (
            f"8 scenarios (1800s), CI+tox(ID/OOD), 6 ablations, league & replay; "
            f"p99={lat['policy_step_p99_us']}us, arena={lat['arena_full_events_per_s']} ev/s"
        ),
    )
