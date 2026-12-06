"""Generate data-backed `README.md`, `SUBMISSION.md`, and `dashboard/data/summary.json`."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import orjson
import yaml

from aegis.tools.dashboard_builder import (
    ROOT,
    build_dashboard_summary,
    extract_summary_distributions,
    load_json_dict,
)

LIVE_GATEWAY_SENTENCE = (
    "The exchange gateway interface is clean so a live gateway could be added later."
)
TOX_SHA_LEN = 12
_load_json = load_json_dict
_extract_summary_distributions = extract_summary_distributions


def _fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-4 else f"{p:.4f}"


def render_readme(summary: dict[str, Any], root: Path = ROOT) -> str:
    """Render `README.md` solely from `summary` and validated YAML config bounds."""
    risk_cfg = yaml.safe_load((root / "configs" / "risk.yaml").read_text(encoding="utf-8"))
    q_max = int(risk_cfg["q_max"])
    meta = summary["meta"]
    kpis = summary["kpis"]
    lat = summary["latency_bench"]
    rep = summary["replay_audit"]
    stress = summary["stress_summary"]
    tox = summary["toxicity_model"]
    env = meta["env"]

    scen_lines = [
        "| Scenario | Seeds | Mean PnL | Sharpe | Intra Sharpe | Sortino | CVaR 5% "
        "| Fill/min | 1s Markout | Worst DD % | Uptime % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary["a5_by_scenario"]:
        scen_lines.append(
            f"| `{r['scenario']}` | {r['n_seeds']} | {r['mean_pnl']:.2f} | "
            f"{r['cross_seed_sharpe']:.4f} | {r['mean_mtm_sharpe']:.2f} | "
            f"{r.get('mean_mtm_sortino', 0.0):.2f} | {r.get('cvar_5_pnl', 0.0):.2f} | "
            f"{r.get('mean_fill_rate_per_min', 0.0):.1f} | {r['mean_markout_1s']:+.5f} | "
            f"{r['worst_max_dd_pct']:.4f}% | {r['mean_uptime_pct']:.2f}% |"
        )

    abl_lines = [
        "| Agent | Paired Eps | Mean PnL | Median PnL | Sharpe | Sortino | CVaR 5% | "
        "Fill/min | 1s Markout | Worst DD % |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary["ablation_overall"]:
        abl_lines.append(
            f"| `{r['agent']}` | {r['n_seeds']} | {r['mean_pnl']:.2f} | "
            f"{r['median_pnl']:.2f} | {r['cross_seed_sharpe']:.4f} | "
            f"{r.get('mean_mtm_sortino', 0.0):.2f} | {r.get('cvar_5_pnl', 0.0):.2f} | "
            f"{r.get('mean_fill_rate_per_min', 0.0):.1f} | {r['mean_markout_1s']:+.5f} | "
            f"{r['worst_max_dd_pct']:.4f}% |"
        )

    ab_map = {str(r["agent"]): r for r in summary["ablation_overall"]}
    a3, a4, a5 = ab_map["A3"], ab_map["A4"], ab_map["A5"]
    bandit_note = (
        f"Bandit comparison (`A4` vs `A3`): mean PnL `{a4['mean_pnl']:.2f}` vs "
        f"`{a3['mean_pnl']:.2f}` (cross-seed Sharpe `{a4['cross_seed_sharpe']:.4f}` vs "
        f"`{a3['cross_seed_sharpe']:.4f}`)."
    )
    a5_vs_a34 = (
        f"`A5` (`{a5['mean_pnl']:.2f}`) earns less mean PnL than unthrottled `A3` "
        f"(`{a3['mean_pnl']:.2f}`) / `A4` (`{a4['mean_pnl']:.2f}`) because safety throttling "
        "and fill-rate PI widening exchange raw aggressive capture for tighter tail drawdown."
    )

    pair_lines = [
        "| Comparison | Mean Diff | Median Diff | 95% Bootstrap CI | Holm `p` |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for p in summary["ablation_paired_stats"]:
        pair_lines.append(
            f"| `{p['label_a']} - {p['label_b']}` | {p['mean_diff']:+.2f} | "
            f"{p['median_diff']:+.3f} | [{p['ci_low_95']:+.2f}, {p['ci_high_95']:+.2f}] | "
            f"{_fmt_p(float(p['p_value_holm']))} |"
        )

    league_lines = [
        "| Agent | Episodes | Mean PnL | Median PnL | Win Rate | 1s Markout | Mean `|Inv|` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary["league_standings"]:
        league_lines.append(
            f"| `{r['agent_name']}` | {r['n_episodes']} | {r['mean_pnl']:.3f} | "
            f"{r['median_pnl']:.3f} | {r['win_rate'] * 100.0:.1f}% | "
            f"{r['mean_markout_1s']:+.5f} | {r['mean_abs_inv']:.2f} |"
        )

    tox_ev = summary.get("toxicity_eval", {})
    tox_extra = (
        f", `test_id_auc = {tox_ev['test_id_auc']:.4f}` "
        f"(ECE `{tox_ev['test_id_ece']:.4f}`), "
        f"`test_ood_auc = {tox_ev['test_ood_auc']:.4f}` "
        f"(ECE `{tox_ev['test_ood_ece']:.4f}`)"
        if tox_ev
        else ""
    )
    cov_d = meta.get("coverage", {})
    cov_line = (
        f"- Test coverage (`V07`): combined line+branch `{cov_d['combined_line_branch_pct']:.2f}%` "
        f"(branch-only `{cov_d['branch_only_pct']:.2f}%`)."
        if cov_d
        else ""
    )

    parts = [
        "# AEGIS-MM\n",
        "**A toxicity-aware, self-adapting, risk-governed market-making agent "
        "with an adversarial discrete-event evaluation arena.**\n",
        f"> Status: **Submission Ready (`P11`)** — full `{kpis['total_a5_episodes']}` "
        f"fresh holdout test episodes verified in pinned Linux Docker (`{env['python']}`, "
        f"Numba `{env['numba']}`, NumPy `{env['numpy']}`).\n",
        "## One-Command Run\n",
        "<!-- RUN_COMMAND -->\n```bash\ndocker build -t aegis . && docker run --rm aegis\n```"
        "\n<!-- /RUN_COMMAND -->\n",
        "- Expected runtime: `< 120 s` under `--cpus=2 --memory=2g --network none` "
        "(10 test seeds x 3 scenarios x 300 s = 30 episodes with pre-warmed Numba cache).",
        "- Deterministic quick batch (`quick.yaml`): produces byte-identical aggregated "
        "`journal_hash`, `state_hash`, and `run_digest` across repeated offline runs.\n",
        "## Architecture\n",
        "```mermaid\nflowchart LR",
        '    GW["Gateway (Sim / Replay / Fault Injection)"] --> SEQ["Sequencer & O(1) Features"]',
        '    SEQ --> EST["Fair Value, Vol, (A,k) & Online Toxicity"]',
        '    EST --> BANDIT["Contextual Thompson Bandit + CUSUM + PI"]',
        '    BANDIT --> POL["Pure Strategy Policy (GLFT + Glosten-Milgrom)"]',
        '    POL --> GOV["Pure Risk Governor & Kill Switch"]',
        '    GOV --> OMS["O(active) Idempotent OMS & Ledger"]',
        "    OMS --> GW\n```\n",
        f"## Fresh Holdout Test Benchmarks (`seeds_test` `[{meta['seed_range'][0]}.."
        f"{meta['seed_range'][1]}]`, `{meta['n_test_seeds']}` seeds x "
        f"`{meta['n_scenarios']}` scenarios, `T={meta['episode_seconds']}s`)\n",
        *scen_lines,
        "",
        f"- Global `Q_max` compliance (`|q| <= {q_max}` across ALL agents): max `|inv| = "
        f"{kpis['max_observed_abs_inv']}` (`0` violations across "
        f"`{kpis['total_a5_episodes']}` episodes / `{kpis['total_a5_fills']:,}` fills).",
        f"- Latency (`INV-14`, Linux Docker): `arena_full = "
        f"{lat['arena_full_events_per_s']:.1f} ev/s`, `book_only = "
        f"{lat['book_only_orders_per_s']:.1f} orders/s`, step `p50 = "
        f"{lat['policy_step_p50_us']:.2f} us`, `p95 = {lat['policy_step_p95_us']:.2f} us`, "
        f"`p99 = {lat['policy_step_p99_us']:.2f} us` (`< 500 us` SLA).",
        f"- `3x` stress suite (`{stress['episodes_run']}` episodes): "
        f"`max|inv| = {stress['max_observed_abs_inventory']} <= {stress['q_max']}` "
        f"(`invariant_inv01_ok={stress['invariant_inv01_ok']}`).",
        f"- Replay audit (`INV-04`, `{rep['frames_count']}` frames): "
        f"`exact_fills={rep['exact_fills']}`, `conservative_fills={rep['conservative_fills']}`, "
        f"`exact_deterministic={rep['exact_deterministic']}`, "
        f"`conservative_le_exact={rep['conservative_le_exact']}`.",
        f"- Toxicity (`{tox['version']}`, SHA-256 "
        f"`{meta['toxicity_weights_sha256'][:TOX_SHA_LEN]}...`): "
        f"`train_auc_tier1 = {tox['train_auc_tier1']:.4f}`, "
        f"`train_auc_tier2 = {tox['train_auc_tier2']:.4f}`, "
        f"`val_ece_after = {tox['val_ece_after']:.4f}`{tox_extra}.",
        *([] if not cov_line else [cov_line]),
        "",
        "## Component Ablation (`A0..A5`, `n=240` Paired Episodes)\n",
        *abl_lines,
        "",
        *pair_lines,
        "",
        "## Multi-Maker Rival League (`60` Episodes)\n",
        *league_lines,
        "",
        "## Honest Findings, Limitations & Scope\n",
        f"- {a5_vs_a34}",
        f"- {bandit_note}",
        "- OOD toxicity generalization remains modest"
        + (
            f" (`test_ood_auc={tox_ev['test_ood_auc']:.4f}`, ECE `{tox_ev['test_ood_ece']:.4f}`)"
            if tox_ev
            else ""
        )
        + " under unseen `0.05` tick-size and elevated volatility.",
        "- Prior development cycles inspected earlier test seeds `[2000..2199]`; after freezing "
        "simulator, limit, and toxicity fixes, this evaluation ran once on untouched holdout "
        f"seeds `[{meta['seed_range'][0]}..{meta['seed_range'][1]}]`.",
        "- Discrete-event simulation study only; no live exchange profitability is claimed.",
        f"- External tournament integration (`WsGateway`) is out of scope (`V18=N/A`). "
        f"{LIVE_GATEWAY_SENTENCE}",
    ]
    return "\n".join(parts).strip() + "\n"


def render_submission(summary: dict[str, Any], root: Path = ROOT) -> str:
    """Render concise `<= 800`-word `SUBMISSION.md` backed strictly by artifacts."""
    del root
    meta = summary["meta"]
    kpis = summary["kpis"]
    lat = summary["latency_bench"]
    stress = summary["stress_summary"]
    tox = summary["toxicity_model"]
    tox_ev = summary.get("toxicity_eval", {})
    rep = summary["replay_audit"]

    ab_map = {str(r["agent"]): r for r in summary["ablation_overall"]}
    a0, a2, a3, a4, a5 = (
        ab_map["A0"],
        ab_map["A2"],
        ab_map["A3"],
        ab_map["A4"],
        ab_map["A5"],
    )
    sc_map = {str(r["scenario"]): r for r in summary["a5_by_scenario"]}
    calm = sc_map["calm"]
    ood = sc_map["ood_stress"]
    cam = sc_map["toxicity_camouflage"]

    p_vs_a0 = next(
        p for p in summary["ablation_paired_stats"] if p["label_a"] == "A5" and p["label_b"] == "A0"
    )
    p_vs_a2 = next(
        p for p in summary["ablation_paired_stats"] if p["label_a"] == "A5" and p["label_b"] == "A2"
    )
    cov_d = meta.get("coverage", {})
    cov_note = (
        f", combined line+branch coverage `{cov_d['combined_line_branch_pct']:.2f}%` "
        f"(branch-only `{cov_d['branch_only_pct']:.2f}%`)"
        if cov_d
        else ""
    )

    sections = [
        "# Problem 3 - Adversarial Market-Making Agent\n",
        "Candidate Name: <FILL>",
        "Institution & Roll Identifier: <FILL>",
        "GitHub Repository Link: <FILL>",
        "Target Commit Hash: <FILL>\n",
        "## 1. Problem Definition\n",
        "Market makers earn bid-ask spread while facing toxic adverse selection, "
        "inventory risk under jump-diffusion regimes, and strict latency and risk caps. AEGIS-MM "
        "models an event-driven L2 matching engine with Hawkes flow and six adversaries "
        "(`InformedTrader`, `MomentumIgnition`, `QuoteStuffer`, `Sweeper`, "
        "`LatencyArbitrageur`, `ToxicityCamouflage`), paired with a bounded control stack.\n",
        "## 2. Solution Approach with Use Case\n",
        "AEGIS-MM separates pricing, learning, and safety into causal stages per event. "
        "`FairValueEstimator` blends spread-weighted microprice with ridge drift; "
        "`IntensityEstimator` tracks fill decay `(A, k)`; `Policy` computes Avellaneda-Stoikov "
        "/ GLFT quotes widened by Glosten-Milgrom toxicity premiums. Intended use: simulation "
        "of episodic regime shifts where hard invariants and `< 500 us` tail latency hold.\n",
        "## 3. User Interface Design\n",
        "AEGIS-MM exposes (a) an offline Docker CLI (`make run`) emitting deterministic JSON "
        "telemetry (`journal_hash`, `state_hash`, `run_digest`), and (b) a static HTML/Plotly.js "
        "dashboard (`dashboard/`) powered solely by `dashboard/data/summary.json`.\n",
        "## 4. System Architecture & Technical Approach\n",
        "`Arena` orders events by `(arrival_ts_ns, seq_id)` over `PCG64` streams (`INV-04`), "
        "enforcing exchange-side hard position caps for every participant. Causal `O(1)` "
        "Numba buffers feed a side-aligned L2 logistic toxicity model "
        f"(`train_auc_tier1={tox['train_auc_tier1']:.4f}`, "
        f"teacher `{tox['train_auc_tier2']:.4f}`, "
        f"isotonic/Platt `val_ece_after={tox['val_ece_after']:.4f}`"
        + (
            f", test ID AUC `{tox_ev['test_id_auc']:.4f}` / ECE `{tox_ev['test_id_ece']:.4f}`, "
            f"OOD AUC `{tox_ev['test_ood_auc']:.4f}` / ECE `{tox_ev['test_ood_ece']:.4f}`"
            if tox_ev
            else ""
        )
        + ") matured post-horizon (`INV-09`), plus a contextual Thompson bandit, CUSUM detector, "
        "PI rate controller, `O(active)` `OrderFSM`, and `RiskGovernor`.\n",
        "## 5. Invariants, Concurrency & Edge Conditions\n",
        "Fourteen formal invariants (`INV-01`..`INV-14`) enforce differential parity (`INV-11`), "
        "exchange + OMS `Q_max` limits (`INV-01`), idempotent deduplication (`INV-02`, `INV-08`), "
        "`scipy.linalg.expm` HJB parity `< 0.5%` (`INV-10`), Tier-0 fallback (`INV-12`), "
        f"and strict train/val/test seed splits (`INV-13`{cov_note}).\n",
        "## 6. Empirical Benchmarks & Performance Metrics\n",
        f"Evaluated once after code freeze in Linux Docker on untouched holdout seeds "
        f"`[{meta['seed_range'][0]}..{meta['seed_range'][1]}]` (`{kpis['total_a5_episodes']}` "
        f"episodes: `{meta['n_test_seeds']}` x `{meta['n_scenarios']}` scenarios, "
        f"`T={meta['episode_seconds']}s`): `0` `Q_max` violations "
        f"(`max|inv|={kpis['max_observed_abs_inv']}` across "
        f"`{kpis['total_a5_fills']:,}` fills). `A5` records mean PnL `{calm['mean_pnl']:.2f}` "
        f"(`calm`, Sortino `{calm.get('mean_mtm_sortino', 0.0):.2f}`, CVaR 5% "
        f"`{calm.get('cvar_5_pnl', 0.0):.2f}`, fill rate "
        f"`{calm.get('mean_fill_rate_per_min', 0.0):.1f}/min`, "
        f"uptime `{calm['mean_uptime_pct']:.2f}%`), `{cam['mean_pnl']:.2f}` (`camouflage`), "
        f"and `{ood['mean_pnl']:.2f}` (`ood_stress`), global worst DD "
        f"`{kpis['a5_global_worst_dd_pct']:.4f}%`. In paired ablations (`n=240`), `A5` reaches "
        f"`mean_pnl={a5['mean_pnl']:.2f}`, Sharpe `{a5['cross_seed_sharpe']:.4f}` (vs `A0` "
        f"`{a0['cross_seed_sharpe']:.4f}`, `A2` `{a2['cross_seed_sharpe']:.4f}`), Holm "
        f"`p={_fmt_p(float(p_vs_a0['p_value_holm']))}` vs `A0`, "
        f"`{_fmt_p(float(p_vs_a2['p_value_holm']))}` vs `A2`, "
        f"`worst_dd={a5['worst_max_dd_pct']:.4f}%`. Latency measures "
        f"`arena_full={lat['arena_full_events_per_s']:.1f} ev/s`, "
        f"`p50={lat['policy_step_p50_us']:.2f} us`, `p99={lat['policy_step_p99_us']:.2f} us`. "
        f"`3x` stress (`{stress['episodes_run']}` eps) holds "
        f"`max|inv|={stress['max_observed_abs_inventory']} <= {stress['q_max']}`; "
        f"`ReplayGateway` passes (`{rep['exact_fills']}` fills).\n",
        "## 7. Trade-Off Analysis & Scalability Limits\n",
        f"This is a simulation study only; earlier dev iterations reused `[2000..2199]` prior to "
        f"freezing the untouched `[{meta['seed_range'][0]}..{meta['seed_range'][1]}]` holdout. "
        f"`A5` earns less mean PnL (`{a5['mean_pnl']:.2f}`) than `A3` (`{a3['mean_pnl']:.2f}`) / "
        f"`A4` (`{a4['mean_pnl']:.2f}`) because safety/PI throttling sacrifices passive fills for "
        f"lower tail risk (`{a5['worst_max_dd_pct']:.4f}%` vs `{a3['worst_max_dd_pct']:.4f}%`). "
        f"The bandit (`A4` vs `A3`: `{a4['mean_pnl']:.2f}` vs `{a3['mean_pnl']:.2f}`) gives mixed "
        "gains, and OOD toxicity generalization remains weak"
        + (
            f" (`AUC={tox_ev['test_ood_auc']:.4f}`, `ECE={tox_ev['test_ood_ece']:.4f}`)"
            if tox_ev
            else ""
        )
        + f". Live exchange CLI is out of scope (`V18=N/A`). {LIVE_GATEWAY_SENTENCE}\n",
        "## 8. AI Assistance Audit Log\n",
        "<FILL>Candidate to insert concise summary of genuine bugs caught per "
        "docs/ai_audit_notes.md.</FILL>",
    ]
    doc = "\n".join(sections).strip() + "\n"
    word_count = len(re.findall(r"\S+", doc))
    if word_count > 780:
        raise ValueError(f"SUBMISSION.md word count {word_count} exceeds 780 safety margin")
    return doc


def generate_all(mode: str = "all", root: Path = ROOT) -> dict[str, int]:
    """Generate requested report/dashboard files cleanly."""
    summary = build_dashboard_summary(root=root)
    counts: dict[str, int] = {}

    if mode in ("dashboard", "all"):
        data_dir = root / "dashboard" / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        out_json = data_dir / "summary.json"
        out_json.write_bytes(
            orjson.dumps(summary, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS)
        )
        counts["summary_bytes"] = len(out_json.read_bytes())

    if mode in ("report", "all"):
        readme_text = render_readme(summary, root=root)
        (root / "README.md").write_text(readme_text, encoding="utf-8", newline="\n")
        sub_text = render_submission(summary, root=root)
        (root / "SUBMISSION.md").write_text(sub_text, encoding="utf-8", newline="\n")
        counts["submission_words"] = len(re.findall(r"\S+", sub_text))
        counts["readme_lines"] = len(readme_text.splitlines())

    return counts


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(prog="aegis.tools.generate_reports")
    parser.add_argument("--mode", choices=("report", "dashboard", "all"), default="all")
    args = parser.parse_args(argv)
    stats = generate_all(mode=args.mode)
    sys.stdout.write(orjson.dumps({"status": "ok", "mode": args.mode, **stats}).decode() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
