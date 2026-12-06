# Problem 3 - Adversarial Market-Making Agent

Candidate Name: Shivansh Shukla
Institution & Roll Identifier: VIT BHOPAL, 23BAI10457
GitHub Repository Link: <FILL>
Target Commit Hash: <FILL>

## 1. Problem Definition

Market makers earn bid-ask spread while facing toxic adverse selection from faster informed flow, inventory risk under jump-diffusion regimes, and strict latency and risk limits. AEGIS-MM models both sides cleanly: an event-driven L2 matching engine populated with Hawkes liquidity and six adversaries (`InformedTrader`, `MomentumIgnition`, `QuoteStuffer`, `Sweeper`, `LatencyArbitrageur`, `ToxicityCamouflage`), plus a latency-bounded control stack governed by unbypassable hard exposure caps (`Q_max`).

## 2. Solution Approach with Use Case

AEGIS-MM separates pricing, learning, and safety into pure functional stages per event (`(state, event) -> (state, actions)`). A causal `FairValueEstimator` blends spread-weighted microprice with ridge drift; `IntensityEstimator` tracks fill decay `(A, k)`; `Policy` computes Avellaneda-Stoikov / GLFT reservations and bounded-inventory spreads widened by Glosten-Milgrom toxicity premiums. Intended use: institutional quoting under episodic regime shifts where explainability, hard invariants, and strict tail latency (`< 500 us`) outweigh opaque deep RL policies.

## 3. User Interface Design

AEGIS-MM exposes two interfaces: (a) an offline Docker CLI (`make run`) emitting reproducible JSON telemetry (`journal_hash`, `state_hash`, `run_digest`, `tox_ece`, `adapt_regime`), and (b) a static HTML/Plotly.js explorer (`dashboard/`) powered solely by committed evaluation JSON (`dashboard/data/summary.json`) showing scenario benchmarks, paired ablations, markouts, calibration grid, rival league, and stress/replay audits.

## 4. System Architecture & Technical Approach

`Arena` orders messages deterministically via `(arrival_ts_ns, seq_id)` over hierarchical `PCG64` `SeedSequence` streams (`INV-04`). Updates flow through `O(1)` Numba circular buffers, side-aligned online L2 logistic toxicity inference (`train_auc_tier1=0.5792` vs offline teacher `0.5927`, isotonic/Platt `val_ece_after=0.0056`, test ID AUC `0.6598` / ECE `0.0747`, OOD AUC `0.5662` / ECE `0.1466`) matured strictly post-horizon (`INV-09`), and a contextual Thompson bandit with window-boundary CUSUM resets and fill-rate PI anti-starvation. Upstream `O(active)` `OrderFSM` and `RiskGovernor` clamp worst-case exposure over `RESTING + PENDING_NEW + PENDING_CANCEL`.

## 5. Invariants, Concurrency & Edge Conditions

Fourteen formal invariants (`INV-01`..`INV-14`) enforce safety and determinism without mocks: differential testing against an independent list-based FIFO book plus mutation checks (`INV-11`), strict `Q_max` capping including in-flight cancels (`INV-01`), idempotent `OrderFSM` bounded deduplication (`INV-02`, `INV-08`), `scipy.linalg.expm` backward-HJB interior parity `< 0.5%` (`INV-10`), `NaN`/ECE-degradation deterministic Tier-0 fallback (`INV-12`), and strict train/val/test seed separation (`INV-13`), verified locally and inside pinned Linux Docker.

## 6. Empirical Benchmarks & Performance Metrics

Evaluated in pinned Linux Docker across `1600` held-out test episodes (`200` seeds `[2000..2199]` x `8` scenarios, `T=1800s`): zero `Q_max` violations (`max|inv|=50` across `7,582,122` fills). Across scenarios, `A5` achieves mean PnL `173.94` (`calm`), `434.96` (`toxicity_camouflage`), and `16595.39` (`ood_stress`), with global worst drawdown `0.8721%`. In paired ablations (`n=240`), `A5` records highest Sharpe (`0.7304` vs `A0` `0.3308` and `A2` `0.8090`), positive mean diff over `A0` (`+2147.89`, Holm `p=8.81e-24`) and `A2` (`+2402.48`, Holm `p=8.90e-20`), and lowest worst drawdown (`0.8605%`). Micro-benchmarks measure `arena_full=58623.5 ev/s`, `book_only=189326.9 orders/s`, step `p50=63.81 us`, `p99=208.47 us` (`< 500 us` SLA). Under `3x` stress (`30` episodes), `max|inv|=50 <= 50`; counterfactual `ReplayGateway` passes exact/conservative audits (`39` fills).

## 7. Trade-Off Analysis & Scalability Limits

Toxicity defense trades raw fill capture for tail safety: `A5` reduces worst drawdown to `0.8605%` and lifts cross-seed Sharpe (`0.7304`), while unthrottled `A3`/`A4` retain slightly higher tail mean PnL during `quote_stuffing` spikes. Microprice inverse-variance weighting avoids thin-book hole distortion but converges toward passive last-trade anchors when depth vanishes. External live exchange integration (`WsGateway`, tournament CLI) is omitted (`V18=N/A`). The exchange gateway interface is clean so a live gateway could be added later.

## 8. AI Assistance Audit Log

<FILL>Candidate to insert concise summary of genuine bugs caught per docs/ai_audit_notes.md.</FILL>
