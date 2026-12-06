# AEGIS-MM

An adversarial discrete-event market-making simulator and risk-governed quoting agent in Python 3.12 with pre-warmed Numba kernels.
An L2 price-time priority matching engine pairs Poisson/Hawkes liquidity and six adversaries against baselines and our `A5` stack.
All quoting actions pass last through an unbypassable pure-function `RiskGovernor` and `O(active)` `OrderFSM` enforcing `Q_max` and circuit breakers.

## One-Command Run

<!-- RUN_COMMAND -->
```bash
docker build -t aegis . && docker run --rm aegis
```
<!-- /RUN_COMMAND -->

- Expected runtime: `< 120 s` under `--cpus=2 --memory=2g --network none` (10 test seeds `3000–3009` x 3 scenarios x 300 s = 30 episodes with pre-warmed Numba cache).
- Produces byte-identical aggregated `journal_hash`, `state_hash`, and `run_digest` across repeated offline runs.

## Architecture & Data Flow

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

At each event, market snapshots enter from the gateway in strict causal `(arrival_ts_ns, seq_id)` order and update `O(1)` feature ring buffers, inverse-variance microprice fair value, EWMA/bipower volatility, Bayesian `(A, k)` intensity, and a side-aligned L2 logistic toxicity estimator (labels matured strictly post-horizon). A contextual Thompson bandit with CUSUM resets and a fill-rate PI controller select risk/spread multipliers, which GLFT + Glosten-Milgrom turn into tick-rounded candidate quotes. Finally, `RiskGovernor` and `OrderFSM` enforce worst-case `Q_max` (including pending cancels), price collars, rate caps, and hard drawdown halts before orders return to `Arena`.

## Fresh Holdout Benchmarks (`seeds_test` `[3000..3199]`, `200` seeds x `8` scenarios, `T=1800s`)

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

- Global `Q_max` compliance (`|q| <= 50` across all agents in `Arena`): max `|inv| = 50` (`0` violations across `1600` episodes / `2,776,738` fills).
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

## Formal Invariants (`INV-01`..`INV-14`)

| Invariant | Guarantee | Primary Verification Tests |
| --- | --- | --- |
| `INV-01` | Worst-case + exchange inventory `<= Q_max` | `tests/property/test_risk_oms_invariants.py`, `tests/unit/test_exchange.py` |
| `INV-02` | Stale data / disconnect cancels & recovers safely | `tests/property/test_risk_oms_invariants.py` |
| `INV-03` | Zero-sum cash + inventory conservation every event | `tests/property/test_exchange_invariants.py` |
| `INV-04` | Deterministic replay & identical journal/state hashes | `tests/property/test_exchange_invariants.py` |
| `INV-05` | Valid positive tick-aligned quotes (`bid < ask`) | `tests/property/test_strategy_invariants.py` |
| `INV-06` | Price collar, token-bucket rate, & cancel/fill caps | `tests/property/test_risk_oms_invariants.py` |
| `INV-07` | Hard kill-switch `HALT` irreversible within episode | `tests/property/test_risk_oms_invariants.py` |
| `INV-08` | Idempotent `OrderFSM` under fault injection | `tests/property/test_risk_oms_invariants.py` |
| `INV-09` | Zero oracle, clock, or future-state leakage | `tests/property/test_strategy_invariants.py` |
| `INV-10` | AS exactness & GLFT HJB matrix-exp parity `< 0.5%` | `tests/unit/test_strategy_parity.py` |
| `INV-11` | `OrderBook` matches slow FIFO `ReferenceBook` | `tests/differential/test_book_differential.py` |
| `INV-12` | Deterministic Tier-0 fallback on ECE degradation / NaN | `tests/unit/test_toxicity.py` |
| `INV-13` | Strictly disjoint train/val/test seed ranges | `tests/test_seed_split.py` |
| `INV-14` | Hot-path `p99 < 500 us` and `Arena > 20k ev/s` | `tests/perf/test_latency_inv14.py` |

## Repository Map

| Path | Contents |
| --- | --- |
| `src/aegis/core/` | Config schemas, `PCG64` RNG streams, deterministic clock, hashing |
| `src/aegis/exchange/` | Price-time L2 `OrderBook`, discrete-event `Arena`, `EventJournal` |
| `src/aegis/world/` | Jump-diffusion fundamental `V_t` & Hawkes/Poisson arrivals |
| `src/aegis/agents/` | Baselines (`A0..A5`), 6 adversaries, rivals, multi-agent sim runner |
| `src/aegis/strategy/` | `O(1)` features, microprice/vol, `(A, k)` intensity, AS/GLFT, bandit/PI |
| `src/aegis/toxicity/` | Causal maturation pipeline, logistic estimator, offline trainer |
| `src/aegis/risk/` & `oms/` | Pure `RiskGovernor`, `KillSwitch`, `O(active)` `OrderFSM`, ledger |
| `src/aegis/gateway/` | `ExchangeGateway`, `SimGateway`, `ReplayGateway`, fault injector |
| `src/aegis/eval/` & `tools/` | `runner.py`, ablation/league/CI stats, `verify` (`V01–V20`), `finalize` |
| `configs/` & `locks/` | Validated scenario, agent, risk, eval YAMLs & SHA-256 lockfiles |
| `tests/` | Unit, property (`Hypothesis`), differential, adversarial, integration, perf |
| `dashboard/` & `docs/` | Static Plotly explorer (`summary.json`), ADRs, audit log, defense guide |

## Honest Findings & Limitations

- Measured paired ablations (`n=240`) show `A5` earns less mean PnL (`237.59`) than `A1` (`332.75`), `A2` (`311.57`), `A3` (`301.73`), and `A4` (`301.40`), and `A5` also loses to `A0` in `ood_stress` (`A5 - A0 = -506.47`, Holm `p = 1.39e-05`) where `Arena` caps `A0` at `Q_max = 50`. Explaining `A5 < A0` in `ood_stress` via `0.05` tick spacing is a **hypothesis**, not directly tested in isolation.
- **Neither the toxicity model (`A3` vs `A2`: `301.73` vs `311.57`) nor the contextual bandit (`A4` vs `A3`: `301.40` vs `301.73`) produced a measurable mean PnL gain in this simulator.**
- OOD toxicity generalization remains modest (`test_ood_auc=0.6672`, ECE `0.0132`; earlier pre-fix `b0b0562` had `test_ood_auc=0.5662`, ECE `0.1466`).
- Caveat on earlier `[2000..2199]` `b0b0562` numbers: earlier results (including `ood_stress ~95x calm`) were inflated by an unbounded `QuoteStuffer` opposite-touch ratchet (`+85k`/`-88k` inventory) and unanchored `NoiseTrader`, exposed by PnL decomposition and fixed prior to freezing `[3000..3199]`.
- Prior development cycles inspected earlier test seeds `[2000..2199]`; after freezing simulator/limit/toxicity fixes (`609394f`), an initial `3000–3199` run executed, followed only by a 1-line duplicate barrel import cleanup (`17b8cb8`), audit tooling/tests, and `finalize.py` (`99b549a`) with zero re-tuning before the final evaluation run.
- Discrete-event simulation study only; no live exchange profitability is claimed.
- External tournament integration (`WsGateway`) is out of scope (`V18=N/A`). The exchange gateway interface is clean so a live gateway could be added later.
