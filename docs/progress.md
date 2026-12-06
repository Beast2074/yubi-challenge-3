# AEGIS-MM Step 1–3 Final Run & Progress Log

## 1. Branch Reconciliation (`2026-12-06 13:09 +05:30`)
- Merged `wip-improvements` (`2f838d9`, post-fallback simulator/limit/toxicity/metric/gate fixes) with `main` (`99b549a`, `finalize.py` prefilled header hotfix) cleanly at commit `36a91f39cb1e3bf49d1b4aa03a217b1730752de6`.
- Local gates prior to Step 2 launch: `ruff check --no-cache` clean, `ruff format --check` (112 files) clean, `mypy --strict` (84 source files) clean, `cleanup_audit` (`<= 400` lines/file, 0 dead symbols, 0 orphan configs) clean, `tests/unit/test_exchange.py` + `tests/perf/` (`9 passed in 2.77s`), and `tasks test-docker` (`116 passed, 2 skipped` in `111.89s`; the lone failure was expected `V12` stale `code_config_sha256` prior to re-running Step 2 on `36a91f39`).

## 2. Metrics & Coverage Summary (Prior Clean `3000–3199` Run `task-2351`, Overwritten Once Step 2 Completes)
- `A5` per-scenario (`n=200`, `1800s`):
  - `calm`: Mean PnL `45.33`, Cross-seed Sharpe `9.6731`, Intra Sharpe `171.55`, Sortino `244.54`, CVaR 5% `30.34`, Fill rate `58.6/min`, Uptime `98.50%`, `max|inv|=10`.
  - `volatile`: Mean PnL `112.05`, Sharpe `16.6305`, Intra Sharpe `139.11`, Sortino `202.41`, CVaR 5% `95.96`, Fill rate `62.9/min`, Uptime `93.30%`, `max|inv|=18`.
  - `high_informed`: Mean PnL `39.42`, Sharpe `8.1443`, Intra Sharpe `98.17`, Sortino `140.60`, CVaR 5% `25.73`, Fill rate `52.9/min`, Uptime `96.91%`, `max|inv|=18`.
  - `momentum_ignition`: Mean PnL `241.84`, Sharpe `22.1917`, Intra Sharpe `194.50`, Sortino `289.58`, CVaR 5% `209.23`, Fill rate `68.2/min`, Uptime `87.89%`, `max|inv|=50`.
  - `quote_stuffing`: Mean PnL `53.67`, Sharpe `7.0904`, Intra Sharpe `66.51`, Sortino `95.23`, CVaR 5% `35.56`, Fill rate `41.3/min`, Uptime `89.17%`, `max|inv|=20`.
  - `ood_stress`: Mean PnL `1306.21`, Sharpe `59.5412`, Intra Sharpe `1480.81`, Sortino `2754.38`, CVaR 5% `1262.10`, Fill rate `73.4/min`, Uptime `99.06%`, `max|inv|=12`.
  - `regime_switching`: Mean PnL `64.07`, Sharpe `8.2473`, Intra Sharpe `125.00`, Sortino `180.25`, CVaR 5% `41.41`, Fill rate `56.3/min`, Uptime `95.99%`, `max|inv|=19`.
  - `toxicity_camouflage`: Mean PnL `37.99`, Sharpe `8.0741`, Intra Sharpe `64.49`, Sortino `91.96`, CVaR 5% `25.81`, Fill rate `49.0/min`, Uptime `95.21%`, `max|inv|=17`.
- Paired Ablations (`n=240`): `A0` `-132.51` (`Sharpe -0.1593`), `A1` `332.75`, `A2` `311.57`, `A3` `301.73`, `A4` `301.40`, `A5` `237.59` (`Sharpe 0.5780`, `Sortino 500.45`, `CVaR 5% 27.55`, `Fill rate 57.6/min`, `worst_dd 0.1045%`).
- Coverage labeling: `88.82%` on `b0b0562` and `87.91%` on `wip-improvements` (`task-2385`) are **combined line+branch** percentages (`coverage.py` `totals.percent_covered`); branch-only percentages (`percent_branches_covered`) are `~77.5%` (`b0b0562`) and `75.76%` (`task-2385`).

## 3. Periodic Full-Run Status Log (`task-2581`)
- `13:09:34 +05:30` | `task-2581` launched cleanly on committed `36a91f39` (`200 x 8 x 1800s`, `3000–3199`) | Expected end `~14:58 PM IST` | Blockers: none.
- `13:39:57 +05:30` | `loving_diffie` running at `1585.11% CPU` / `3.75 GiB` (`16/16` workers, `avg_utime=1802.4s`, ~28% elapsed of `1h48m`) | On track for `~14:58 PM IST` | Blockers: none.
- `14:10:16 +05:30` | `loving_diffie` at `1599.07% CPU` / `4.00 GiB` (Phase 1 `1,440` ablation episodes completed; Phase 2 `extra_a5_episodes` fresh `16/16` workers at `avg_utime=964.9s`, ~56% elapsed of `1h48m`) | On track for `~14:58 PM IST` | Blockers: none.
- `14:30:52 +05:30` | **2:30 PM Cut-Line Check:** `loving_diffie` at `1600.24% CPU` / `5.12 GiB` (`PIDs 60..75` at `~2188.0s` each; `81m18s` of `1h48m` = ~75% elapsed) | **On track to finish ~14:58 PM IST (before 3:15 PM cutoff)** | Blockers: none.
- `14:47:54 +05:30` | **`task-2581` COMPLETED** cleanly in `1h 38m 20s` (exit 0, ~27 min ahead of 3:15 PM cutoff); `latency_bench` (`p50=63.47 us`, `p95=94.47 us`, `p99=207.26 us`, `arena_full=56,237.0 ev/s`, `book_only=184,255.7 orders/s`) and `A5` scenario metrics written to `artifacts/full/`. | Blockers: none.
- `14:56:00 +05:30` | Coverage (`117 passed in 453.68s`: combined line+branch `88.45%`, branch-only `76.55%`) & `tasks report` refreshed; honest docs (`README.md`, `SUBMISSION.md`, `docs/defense_prep.md`) committed cleanly prior to final `verify`, `test-docker`, and clean-room x2 checks.
