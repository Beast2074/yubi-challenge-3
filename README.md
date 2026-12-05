# AEGIS-MM

**A toxicity-aware, self-adapting, risk-governed market-making agent with an adversarial discrete-event evaluation arena.**

> Status: **Submission Ready (`P8`)** — full `1600` held-out test episodes verified in pinned Linux Docker (`3.12.6`, Numba `0.68.1`, NumPy `2.5.5`).

## One-Command Run

<!-- RUN_COMMAND -->
```bash
docker build -t aegis . && docker run --rm aegis
```
<!-- /RUN_COMMAND -->

- Expected runtime: `< 120 s` under `--cpus=2 --memory=2g --network none` (typically ~3–5 s with pre-warmed Numba AOT cache).
- Deterministic demo seed (`quick.yaml`, seed `2000`): produces byte-identical `journal_hash`, `state_hash`, and `run_digest` across repeated offline runs.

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

## Held-Out Test Benchmarks (`seeds_test` `[2000..2199]`, `200` seeds x `8` scenarios, `T=300s`)

| Scenario | Seeds | Mean PnL | Median PnL | Sharpe | Win % | 1s Markout | Worst DD % | Uptime % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `calm` | 200 | 27.41 | 26.04 | 0.7371 | 96.5% | +0.06656 | 0.1445% | 83.53% |
| `volatile` | 200 | 178.68 | 96.14 | 0.6816 | 99.0% | +0.13701 | 0.6740% | 69.43% |
| `high_informed` | 200 | 25.78 | 19.65 | 0.4596 | 97.0% | +0.04447 | 0.1897% | 80.68% |
| `momentum_ignition` | 200 | 724.84 | 662.16 | 1.2679 | 99.5% | +0.12910 | 0.4717% | 47.95% |
| `quote_stuffing` | 200 | 3176.99 | 3151.68 | 3.4589 | 100.0% | +0.04496 | 0.2092% | 48.68% |
| `ood_stress` | 200 | 4105.08 | 4265.31 | 4.3204 | 100.0% | +0.36578 | 0.4482% | 39.97% |
| `regime_switching` | 200 | 51.24 | 45.06 | 0.9233 | 99.0% | +0.10535 | 0.1137% | 81.12% |
| `toxicity_camouflage` | 200 | 32.80 | 18.02 | 0.3826 | 89.0% | +0.04208 | 0.1606% | 78.94% |

- Global `Q_max` compliance (`|q| <= 50`): max `|inv| = 50` (`0` violations across `1600` episodes / `1,091,149` fills).
- Latency (`INV-14`, Linux Docker): `arena_full = 54600.1 ev/s`, `book_only = 186365.6 orders/s`, step `p50 = 63.49 us`, `p95 = 94.52 us`, `p99 = 136.63 us` (`< 500 us` SLA).
- `3x` stress suite (`30` episodes): `max|inv| = 50 <= 50` (`invariant_inv01_ok=True`).
- Replay audit (`INV-04`, `120` frames): `exact_fills=39`, `conservative_fills=39`, `exact_deterministic=True`, `conservative_le_exact=True`.
- Toxicity (`tier1-round2-v1`, SHA-256 `e670dc81b438...`): `train_auc_tier1 = 0.5792`, `train_auc_tier2 = 0.5927`, `val_ece_after = 0.0056`.

## Component Ablation (`A0..A5`, `n=240` Paired Episodes)

| Agent | Paired Eps | Mean PnL | Median PnL | Sharpe | Win % | 1s Markout | Worst DD % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0` | 240 | 462.97 | -78.32 | 0.2851 | 18.3% | -0.02754 | 1.1765% |
| `A1` | 240 | 6.41 | 27.26 | 0.0293 | 84.2% | +0.10399 | 1.2679% |
| `A2` | 240 | 283.41 | 43.07 | 0.5795 | 92.1% | +0.08577 | 0.8490% |
| `A3` | 240 | 1423.40 | 60.95 | 0.5671 | 98.8% | +0.10210 | 0.5746% |
| `A4` | 240 | 1392.90 | 68.38 | 0.5882 | 98.3% | +0.10117 | 0.5545% |
| `A5` | 240 | 971.35 | 81.85 | 0.6312 | 97.5% | +0.11788 | 0.3902% |

| Comparison | Mean Diff | Median Diff | 95% Bootstrap CI | Holm `p` |
| --- | ---: | ---: | --- | ---: |
| `A5 - A0` | +508.38 | +125.865 | [+353.51, +675.89] | 1.93e-22 |
| `A5 - A1` | +964.93 | +0.933 | [+761.66, +1183.58] | 1.35e-06 |
| `A5 - A2` | +687.94 | +7.785 | [+519.87, +873.44] | 1.22e-13 |
| `A5 - A3` | -452.06 | +0.445 | [-648.52, -275.53] | 0.1086 |
| `A5 - A4` | -421.55 | +0.317 | [-601.30, -257.80] | 0.0603 |

## Multi-Maker Rival League (`60` Episodes)

| Agent | Episodes | Mean PnL | Median PnL | Win Rate | 1s Markout | Mean `|Inv|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rival_FixedASMM` | 60 | 19.777 | 4.544 | 40.0% | +0.34191 | 7.35 |
| `rival_PennyJumper` | 60 | 18.848 | 5.832 | 48.3% | +0.02251 | 11.33 |
| `aegis_a5` | 60 | 6.340 | 2.434 | 0.0% | +0.03848 | 1.82 |
| `rival_TightSpreadRivalMM` | 60 | -8.167 | -2.541 | 8.3% | -0.00625 | 1.92 |
| `rival_SkewedRivalMM` | 60 | -9.798 | -2.906 | 0.0% | -0.01009 | 4.25 |
| `rival_SymmetricMM` | 60 | -24.570 | -13.412 | 3.3% | -0.01302 | 22.03 |

## Formal Invariants (`INV-01`..`INV-14`)

| ID | Guarantee | Enforcement & Verification |
| --- | --- | --- |
| `INV-01` | Strict `|q| <= Q_max` incl. `PENDING_CANCEL` | `RiskGovernor` + Hypothesis |
| `INV-02` | Idempotent `OrderFSM` under drops & dupes | `OrderFSM` LRU + fault tests |
| `INV-03` | Cash + inventory conservation | `Exchange` + Hypothesis |
| `INV-04` | Byte-identical determinism & replay | `PCG64` + `ReplayGateway` |
| `INV-05` | Strict bid `<` ask post-rounding | `Policy` + parity tests |
| `INV-06` | `KillSwitch` monotonic `HALT` escalation | `KillSwitch` FSM tests |
| `INV-07` | Price collar & token-bucket rate clamping | `RiskGovernor` tests |
| `INV-08` | Safe reconnect & open-order reconcile | `FaultInjectingGateway` |
| `INV-09` | Zero lookahead in feature/label binding | Delayed maturation queue |
| `INV-10` | GLFT vs backward HJB `< 3%` interior parity | `scipy.linalg.expm` parity |
| `INV-11` | Fast book matches slow FIFO reference | 500+ stream diff + mutations |
| `INV-12` | Deterministic Tier-0 fallback on NaN/ECE | `OnlineToxicityEstimator` |
| `INV-13` | Strictly disjoint train/val/test seeds | `test_seed_split.py` |
| `INV-14` | Policy `p99 < 500 us`, arena `>= 20k ev/s` | `test_latency_inv14.py` |

## Make Targets

| Target | Purpose |
| --- | --- |
| `make run` / `run-local` | Run quick deterministic demo in Docker or `.venv` |
| `make test` / `test-full` | Fast suite or full Hypothesis + branch coverage |
| `make lint` / `check` | `ruff check`, `ruff format --check`, `mypy --strict`, pytest |
| `make bench` / `stress` / `full` | Ablations, 3x stress, or 1,600-seed held-out eval |
| `make report` / `dashboard` | Regenerate docs & `dashboard/data/summary.json` |
| `make verify` | Run automated suite (`V01`–`V20`, `V18=N/A`) |
| `make clean` | Remove Python, test, and transient caches |

*(On Windows without `make`, invoke `.venv\\Scripts\\python -m aegis.tools.tasks <target>`.)*

## Limitations & Scope Note

- This is a simulation study; no live exchange profitability is claimed.
- External tournament integration (`WsGateway`, `Codec`, mock server) is out of scope (`V18` marked `N/A`). The exchange gateway interface is clean so a live gateway could be added later.
