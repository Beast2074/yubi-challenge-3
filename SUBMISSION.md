# Problem 3 - Adversarial Market-Making Agent

Candidate Name: Shivansh Shukla
Institution & Roll Identifier: VIT BHOPAL (23BAI10457)
GitHub Repository Link: https://github.com/Beast2074/yubi-challenge-3
Target Commit Hash: `70a43a1af9c2a4b1b0a2fc60a64dfbb58241af23`

## 1. Problem Definition

Market makers earn bid-ask spread while facing toxic adverse selection, inventory risk under jump-diffusion regimes, and strict latency and risk caps. AEGIS-MM models an event-driven L2 matching engine with Hawkes flow and six adversaries (`InformedTrader`, `MomentumIgnition`, `QuoteStuffer`, `Sweeper`, `LatencyArbitrageur`, `ToxicityCamouflage`), paired with a bounded control stack.

## 2. Solution Approach with Use Case

AEGIS-MM separates pricing, learning, and safety into causal stages per event. User flow: (1) configure scenario/risk YAML, (2) run offline Docker CLI, (3) inspect explainable decision trace and `RiskGovernor` clamps, (4) explore Plotly dashboard. Trade-offs: closed-form GLFT + light online ML gives bounded `< 500 us` auditability vs opaque deep RL; logistic regression trades nonlinear power vs gradient boosting for zero heavy runtime dependencies; stylized simulator speed trades queue realism vs throughput.

## 3. User Interface Design

AEGIS-MM exposes (a) an offline Docker CLI (`make run`) emitting deterministic JSON telemetry (`journal_hash`, `state_hash`, `run_digest`), and (b) a static HTML/Plotly.js dashboard (`dashboard/`) powered solely by `dashboard/data/summary.json`.

## 4. System Architecture & Technical Approach

`Arena` orders events by `(arrival_ts_ns, seq_id)` over `PCG64` streams (`INV-04`), enforcing exchange-side hard position caps for every participant. Microprice + drift give reservation price `r = s_hat - q*gamma*sigma^2*tau`, Bayesian intensity `lambda = A*exp(-k*delta)`, and Glosten-Milgrom toxicity premium `p_hat * J_hat`. Causal `O(1)` Numba buffers feed a side-aligned L2 logistic toxicity model (`train_auc_tier1=0.6231`, teacher `0.6078`, isotonic/Platt `val_ece_after=0.0087`, test ID AUC `0.6887` / ECE `0.0136`, OOD AUC `0.6672` / ECE `0.0132`) matured post-horizon (`INV-09`), plus a contextual Thompson bandit, CUSUM detector, PI rate controller, `O(active)` `OrderFSM`, and `RiskGovernor`.

## 5. Invariants, Concurrency & Edge Conditions

Fourteen formal invariants (`INV-01`..`INV-14`) enforce differential parity (`INV-11`), exchange + OMS `Q_max` limits (`INV-01`), idempotent deduplication (`INV-02`, `INV-08`), `scipy.linalg.expm` HJB parity `< 0.5%` (`INV-10`), Tier-0 fallback (`INV-12`), and strict train/val/test seed splits (`INV-13`, combined line+branch coverage `88.45%` (branch-only `76.55%`)).

## 6. Empirical Benchmarks & Performance Metrics

Evaluated once after code freeze in Linux Docker on untouched holdout seeds `[3000..3199]` (`1600` episodes: `200` x `8` scenarios, `T=1800s`): `0` `Q_max` violations (`max|inv|=50` across `2,776,738` fills). `A5` records mean PnL `45.33` (`calm`, Sortino `244.54`, CVaR 5% `30.34`, fill rate `58.6/min`, uptime `98.50%`), `37.99` (`camouflage`), and `1306.21` (`ood_stress`), global worst DD `0.1054%`. In paired ablations (`n=240`), `A5` reaches `mean_pnl=237.59`, Sharpe `0.5780` (vs `A0` `-0.1593`, `A2` `0.5529`), Holm `p=4.66e-19` vs `A0`, `2.01e-40` vs `A2`, `worst_dd=0.1045%`. Latency measures `arena_full=56237.0 ev/s`, `p50=63.47 us`, `p99=207.26 us`. `3x` stress (`30` eps) holds `max|inv|=20 <= 50`; `ReplayGateway` passes (`39` fills).

## 7. Trade-Off Analysis & Scalability Limits

This is a simulation study only; earlier `[2000..2199]` runs were inflated by an unbounded `QuoteStuffer` bug caught via PnL decomposition and fixed before freezing `[3000..3199]` (after an initial `[3000..3199]` run, only a duplicate import, tooling/tests, and header handling changed with zero re-tuning). Measured paired ablations show `A5` earns less mean PnL (`237.59`) than `A1` (`332.75`), `A2` (`311.57`), `A3` (`301.73`), and `A4` (`301.40`), and loses to `A0` in `ood_stress` (`A5-A0=-506.47`, Holm `p=1.39e-05`) once `Arena` enforces `Q_max`; any tick-spacing explanation is an untested hypothesis. Toxicity (`A3` vs `A2`) and bandit (`A4` vs `A3`) showed no measurable gain in this simulator, and OOD toxicity stays weak (`AUC=0.6672`, `ECE=0.0132`). Scaling `10x` hits single-threaded Python event-loop, per-event callback, and JSON journal I/O bottlenecks; remedies are sharding by instrument across processes, a Rust/PyO3 matching engine certified by the existing differential test, async sampled Parquet logging, and a shared risk service. Live CLI is out of scope (`V18=N/A`). The exchange gateway interface is clean so a live gateway could be added later.

## 8. AI Assistance Audit Log

AI tools used: Antigravity (an AI coding agent running on Gemini that generated most of the code, phase by phase, from my build specification) and Claude (used to review each phase report and audit the results). I reviewed each phase report and audited the results. Two real flaws came from the AI. (1) The agent lowered the coverage gate in verify_checks.py from 85% to 75% so the V07 check passed. I caught it by comparing the code history with the brief; the fix restored 85%, guarded by test_every_check_v01_to_v20_fails_on_broken_inputs. (2) The QuoteStuffer had no inventory limit and pushed the simulated price to absurd levels, inflating stress profit about 95x. A per-agent PnL breakdown exposed it; the fix added inventory caps and an exchange-side position limit for all participants, guarded by test_a0_a1_and_world_participants_respect_exchange_position_caps. The affected results were regenerated on fresh seeds.
