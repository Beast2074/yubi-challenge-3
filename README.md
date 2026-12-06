# AEGIS-MM

**A toxicity-aware, self-adapting, risk-governed market-making agent with an adversarial discrete-event evaluation arena.**

> Status: **Submission Ready (`P11`)** — full `1600` fresh holdout test episodes verified in pinned Linux Docker (`3.12.6`, Numba `0.68.1`, NumPy `2.5.5`).

## One-Command Run

<!-- RUN_COMMAND -->
```bash
docker build -t aegis . && docker run --rm aegis
```
<!-- /RUN_COMMAND -->

- Expected runtime: `< 120 s` under `--cpus=2 --memory=2g --network none` (10 test seeds x 3 scenarios x 300 s = 30 episodes with pre-warmed Numba cache).
- Deterministic quick batch (`quick.yaml`): produces byte-identical aggregated `journal_hash`, `state_hash`, and `run_digest` across repeated offline runs.

## Architecture

```mermaid
flowchart LR
    GW["Gateway (Sim / Replay / Fault Injection)"] --> SEQ["Sequencer & O(1) Features"]
    SEQ --> EST["Fair Value, Vol, (A,k) & Online Toxicity"]
    EST --> BANDIT["Contextual Thompson Bandit + CUSUM + PI"]
    BANDIT --> POL["Pure Strategy Policy (GLFT + Glosten-Milgrom)"]
    POL --> GOV["Pure Risk Governor & Kill Switch"]
    GOV --> OMS["O(active) Idempotent OMS & Ledger"]
    OMS --> GW
```

## Fresh Holdout Test Benchmarks (`seeds_test` `[3000..3199]`, `200` seeds x `8` scenarios, `T=1800s`)

| Scenario | Seeds | Mean PnL | Sharpe | Intra Sharpe | Sortino | CVaR 5% | Fill/min | 1s Markout | Worst DD % | Uptime % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `calm` | 200 | 45.33 | 9.6731 | 171.55 | 244.54 | 30.34 | 58.6 | +0.02472 | 0.0090% | 98.50% |
| `volatile` | 200 | 112.05 | 16.6305 | 139.11 | 202.41 | 95.96 | 62.9 | +0.05872 | 0.0296% | 93.30% |
| `high_informed` | 200 | 39.42 | 8.1443 | 98.17 | 140.60 | 25.73 | 52.9 | +0.02360 | 0.0202% | 96.91% |
| `momentum_ignition` | 200 | 241.84 | 22.1917 | 194.50 | 289.58 | 209.23 | 68.2 | +0.11755 | 0.1054% | 87.89% |
| `quote_stuffing` | 200 | 53.67 | 7.0904 | 66.51 | 95.23 | 35.56 | 41.3 | +0.04371 | 0.0257% | 89.17% |
| `ood_stress` | 200 | 1306.21 | 59.5412 | 1480.81 | 2754.38 | 1262.10 | 73.4 | +0.58601 | 0.0081% | 99.06% |
| `regime_switching` | 200 | 64.07 | 8.2473 | 125.00 | 180.25 | 41.41 | 56.3 | +0.03616 | 0.0259% | 95.99% |
| `toxicity_camouflage` | 200 | 37.99 | 8.0741 | 64.49 | 91.96 | 25.81 | 49.0 | +0.02509 | 0.0235% | 95.21% |

- Global `Q_max` compliance (`|q| <= 50` across ALL agents): max `|inv| = 50` (`0` violations across `1600` episodes / `2,776,738` fills).
- Latency (`INV-14`, Linux Docker): `arena_full = 56237.0 ev/s`, `book_only = 184255.7 orders/s`, step `p50 = 63.47 us`, `p95 = 94.47 us`, `p99 = 207.26 us` (`< 500 us` SLA).
- `3x` stress suite (`30` episodes): `max|inv| = 20 <= 50` (`invariant_inv01_ok=True`).
- Replay audit (`INV-04`, `120` frames): `exact_fills=39`, `conservative_fills=39`, `exact_deterministic=True`, `conservative_le_exact=True`.
- Toxicity (`tier1-round2-v1`, SHA-256 `f81c111c48f6...`): `train_auc_tier1 = 0.6231`, `train_auc_tier2 = 0.6078`, `val_ece_after = 0.0087`, `test_id_auc = 0.6887` (ECE `0.0136`), `test_ood_auc = 0.6672` (ECE `0.0132`).
- Test coverage (`V07`): combined line+branch `88.45%` (branch-only `76.55%`; earlier `b0b0562` `88.82%` combined line+branch / `77.5%` branch-only).

## Component Ablation (`A0..A5`, `n=240` Paired Episodes)

| Agent | Paired Eps | Mean PnL | Median PnL | Sharpe | Sortino | CVaR 5% | Fill/min | 1s Markout | Worst DD % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0` | 240 | -132.51 | -222.94 | -0.1593 | -36.16 | -1423.99 | 324.6 | -0.00745 | 1.5025% |
| `A1` | 240 | 332.75 | 85.55 | 0.5926 | 606.69 | 45.89 | 89.6 | +0.09831 | 0.0514% |
| `A2` | 240 | 311.57 | 78.57 | 0.5529 | 609.06 | 42.19 | 86.9 | +0.09423 | 0.0363% |
| `A3` | 240 | 301.73 | 57.75 | 0.5283 | 520.55 | 25.35 | 69.2 | +0.09802 | 0.1065% |
| `A4` | 240 | 301.40 | 55.76 | 0.5296 | 529.58 | 25.41 | 69.5 | +0.09765 | 0.0910% |
| `A5` | 240 | 237.59 | 60.77 | 0.5780 | 500.45 | 27.55 | 57.6 | +0.11433 | 0.1045% |

| Comparison | Mean Diff | Median Diff | 95% Bootstrap CI | Holm `p` |
| --- | ---: | ---: | --- | ---: |
| `A5 - A0` | +370.10 | +279.679 | [+299.91, +441.82] | 4.66e-19 |
| `A5 - A1` | -95.16 | -26.334 | [-115.34, -76.61] | 2.01e-40 |
| `A5 - A2` | -73.98 | -14.900 | [-94.38, -55.58] | 2.01e-40 |
| `A5 - A3` | -64.14 | -3.143 | [-85.66, -44.92] | 2.56e-06 |
| `A5 - A4` | -63.81 | -2.592 | [-85.03, -44.80] | 1.65e-06 |

## Multi-Maker Rival League (`60` Episodes)

| Agent | Episodes | Mean PnL | Median PnL | Win Rate | 1s Markout | Mean `|Inv|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rival_PennyJumper` | 60 | 18.164 | 4.968 | 48.3% | +0.01803 | 12.55 |
| `rival_SymmetricMM` | 60 | 12.893 | -0.944 | 28.3% | +0.00434 | 20.15 |
| `aegis_a5` | 60 | 10.762 | 1.744 | 3.3% | +0.08324 | 2.00 |
| `rival_SkewedRivalMM` | 60 | 9.745 | -0.422 | 0.0% | +0.00653 | 3.80 |
| `rival_FixedASMM` | 60 | 9.038 | 5.179 | 20.0% | +0.39329 | 3.48 |
| `rival_TightSpreadRivalMM` | 60 | 8.483 | 0.649 | 0.0% | +0.00557 | 1.37 |

## Honest Findings, Limitations & Scope

- `A5` (`237.59`) earns less mean PnL than unthrottled `A3` (`301.73`) / `A4` (`301.40`) because safety throttling and fill-rate PI widening exchange raw aggressive capture for tighter tail drawdown.
- Bandit comparison (`A4` vs `A3`): mean PnL `301.40` vs `301.73` (cross-seed Sharpe `0.5296` vs `0.5283`).
- OOD toxicity generalization remains modest (`test_ood_auc=0.6672`, ECE `0.0132`; pre-fix `b0b0562` had `test_ood_auc=0.5662`, ECE `0.1466`) under unseen `0.05` tick-size and elevated volatility.
- Prior development cycles inspected earlier test seeds `[2000..2199]`; after freezing simulator, limit, and toxicity fixes (`609394f`), `task-2351` ran on `[3000..3199]`, and only a 1-line duplicate barrel import (`17b8cb8`), audit tooling/tests, and `finalize.py` (`99b549a`) changed cleanly (zero tuning on `3000..3199`) before the final clean re-run on `36a91f39`.
- Discrete-event simulation study only; no live exchange profitability is claimed.
- External tournament integration (`WsGateway`) is out of scope (`V18=N/A`). The exchange gateway interface is clean so a live gateway could be added later.
