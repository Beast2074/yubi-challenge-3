# AEGIS-MM

**A toxicity-aware, self-adapting, risk-governed market-making agent with an adversarial discrete-event evaluation arena.**

> Status: **Submission Ready (`P8`)** — full `1600` held-out test episodes verified in pinned Linux Docker (`3.12.6`, Numba `0.68.1`, NumPy `2.5.5`).

## One-Command Run

<!-- RUN_COMMAND -->
```bash
docker build -t aegis . && docker run --rm aegis
```
<!-- /RUN_COMMAND -->

- Expected runtime: `< 120 s` under `--cpus=2 --memory=2g --network none` (runs 10 test seeds x 3 scenarios x 300 s = 30 episodes with pre-warmed Numba cache).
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

## Held-Out Test Benchmarks (`seeds_test` `[2000..2199]`, `200` seeds x `8` scenarios, `T=1800s`)

| Scenario | Seeds | Mean PnL | Median PnL | Sharpe | Win % | 1s Markout | Worst DD % | Uptime % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `calm` | 200 | 173.94 | 149.92 | 1.0926 | 97.0% | +0.06934 | 0.8605% | 80.70% |
| `volatile` | 200 | 3886.41 | 4449.34 | 2.1376 | 100.0% | +0.09839 | 0.4606% | 56.26% |
| `high_informed` | 200 | 285.76 | 123.75 | 0.8788 | 99.0% | +0.05156 | 0.5275% | 78.37% |
| `momentum_ignition` | 200 | 6108.82 | 5123.94 | 3.5501 | 100.0% | +0.08606 | 0.8721% | 42.16% |
| `quote_stuffing` | 200 | 11874.59 | 5423.29 | 1.6503 | 100.0% | +0.05794 | 0.2461% | 50.45% |
| `ood_stress` | 200 | 16595.39 | 21289.92 | 2.2122 | 100.0% | +0.37980 | 0.6106% | 40.23% |
| `regime_switching` | 200 | 710.84 | 373.36 | 1.1353 | 99.0% | +0.09367 | 0.7610% | 75.98% |
| `toxicity_camouflage` | 200 | 434.96 | 257.08 | 0.9341 | 96.0% | +0.05593 | 0.6059% | 75.43% |

- Global `Q_max` compliance (`|q| <= 50`): max `|inv| = 50` (`0` violations across `1600` episodes / `7,582,122` fills).
- Latency (`INV-14`, Linux Docker): `arena_full = 58623.5 ev/s`, `book_only = 189326.9 orders/s`, step `p50 = 63.81 us`, `p95 = 108.23 us`, `p99 = 208.47 us` (`< 500 us` SLA).
- `3x` stress suite (`30` episodes): `max|inv| = 50 <= 50` (`invariant_inv01_ok=True`).
- Replay audit (`INV-04`, `120` frames): `exact_fills=39`, `conservative_fills=39`, `exact_deterministic=True`, `conservative_le_exact=True`.
- Toxicity (`tier1-round2-v1`, SHA-256 `e670dc81b438...`): `train_auc_tier1 = 0.5792`, `train_auc_tier2 = 0.5927`, `val_ece_after = 0.0056`, `test_id_auc = 0.6598` (ECE `0.0747`), `test_ood_auc = 0.5662` (ECE `0.1466`).

## Component Ablation (`A0..A5`, `n=240` Paired Episodes)

| Agent | Paired Eps | Mean PnL | Median PnL | Sharpe | Win % | 1s Markout | Worst DD % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0` | 240 | 2170.93 | -406.36 | 0.3308 | 30.4% | -0.01112 | 3.2348% |
| `A1` | 240 | -364.84 | 147.80 | -0.2464 | 75.0% | +0.09293 | 6.0767% |
| `A2` | 240 | 1916.34 | 315.24 | 0.8090 | 94.2% | +0.08741 | 1.6638% |
| `A3` | 240 | 7317.80 | 5002.72 | 0.8182 | 97.9% | +0.10173 | 3.4603% |
| `A4` | 240 | 7167.33 | 5010.39 | 0.8105 | 97.1% | +0.10278 | 3.3258% |
| `A5` | 240 | 4318.82 | 1170.18 | 0.7304 | 98.8% | +0.11274 | 0.8605% |

| Comparison | Mean Diff | Median Diff | 95% Bootstrap CI | Holm `p` |
| --- | ---: | ---: | --- | ---: |
| `A5 - A0` | +2147.89 | +970.894 | [+1423.22, +2843.22] | 8.81e-24 |
| `A5 - A1` | +4683.66 | +967.353 | [+3826.50, +5616.99] | 1.00e-27 |
| `A5 - A2` | +2402.48 | +252.368 | [+1794.53, +3089.01] | 8.90e-20 |
| `A5 - A3` | -2998.98 | -495.512 | [-3640.99, -2385.09] | 1.96e-15 |
| `A5 - A4` | -2848.51 | -409.005 | [-3485.53, -2222.33] | 1.07e-14 |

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
| `INV-10` | GLFT vs backward HJB `< 0.5%` interior parity | `scipy.linalg.expm` parity |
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
