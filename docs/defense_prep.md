# AEGIS-MM Defense Preparation Guide

*Plain-language talking points for whiteboard review, live Q&A, and an honest audit of system limitations.*

---

## Part 1: 10 Whiteboard Topics (Plain Language You Can Say Out Loud)

### 1. System Architecture & Separation of Concerns
"AEGIS-MM splits every tick into four pure stages: **Observe -> Estimate -> Quote -> Guard**. Public market updates enter from an `ExchangeGateway`, feed causal `O(1)` buffers and estimators (fair value, volatility, fill intensity, and online toxicity), pass into an adaptive pricing policy (`GLFT` + Glosten-Milgrom), and finally hit a separate pure `RiskGovernor` and `OrderFSM` before leaving the agent. Because the strategy never talks to the exchange directly and cannot bypass `RiskGovernor` or `OrderFSM`, a bad parameter or bandit arm cannot breach `Q_max` or price collars."

### 2. Price-Time Priority Order Book & Exchange-Side Hard Caps
"The exchange simulator runs a continuous-time L2 `OrderBook` keyed by price level and FIFO queue order, supporting `LIMIT`, `POST_ONLY`, `IOC`, `CANCEL`, `REPLACE`, and self-trade prevention (`STP`). In addition to client-side `RiskGovernor` caps, `Arena` enforces `inventory + open_qty <= max_position` directly inside submit and replace handling for **every** participant (A0–A5, noise, rivals, and adversaries). That closed the post-P2 gap where unguarded baselines like A0/A1 hit `51–52` shares when fills arrived while a cancel was still in flight."

### 3. Event-Sourced Determinism & Replayability (`INV-03`, `INV-04`)
"There is zero `time.time()` or shared global RNG anywhere in simulation or strategy. One master seed feeds a `PCG64` `SeedSequence` tree giving each subsystem its own independent stream. Events execute in strict `(arrival_ts_ns, seq_id)` heap order, and every action appends to a SHA-256 hash-chained `EventJournal`. `ReplayGateway` replays raw recorded frames under both `EXACT` and strict queue-conservative `CONSERVATIVE` modes (`conservative_fills <= exact_fills`). Repeated offline Docker runs produce byte-identical `journal_hash`, `state_hash`, and `run_digest`."

### 4. Analytical Optimal Control (Avellaneda-Stoikov & GLFT) & `INV-10` Parity
"Instead of training a black-box RL network, we solve optimal quoting analytically. `as_offsets` computes Avellaneda-Stoikov reservation prices and optimal spreads for unconstrained inventory, while `glft_offsets` uses the Guéant-Lehalle-Fernández-Tapia bounded-inventory approximation over `q in [-Q_max, Q_max]`. In the long-horizon interior (`c * k < 0.25`, `|q| <= Q/4`, `tau_s >= 180s`), our closed-form offsets match an exact backward HJB matrix-exponential solver (`scipy.linalg.expm`) to `< 0.5%` (`INV-10`), while smoothly curving quotes to zero out risky sides near `±Q_max`."

### 5. Causal Fair Value, Volatility & Fill-Intensity `(A, k)`
"`FairValueEstimator` blends L1/L2 microprice with `last_price` using inverse-variance spread weighting (`w = min(1, (4 * tick_size / spread)^2)`), so wide thin-book holes don't whip-saw our anchor, adds a small causal ridge drift, and clamps `s_hat >= tick_size`. Volatility blends fast EWMA with jump-robust bipower variation so single price spikes don't freeze quoting forever. `IntensityEstimator` tracks empirical fill decay `lambda(delta) = A * exp(-k * delta)` with Bayesian shrinkage toward priors, keeping quotes responsive even early in an episode."

### 6. Online Adverse Selection & Leak-Free Toxicity (`INV-09`, `INV-12`)
"Our toxicity estimator predicts `P(adverse markout >= threshold | quote-time features, side)` rather than trusting VPIN alone (which tracks raw volume/volatility). Every feature vector is snapshotted strictly at quote **submission** time, directionalized by side (`-1` bid, `+1` ask), z-score clamped to `[-5, 5]`, and held in a `PendingMaturedSample` queue until `now >= fill_ts + toxicity_horizon_ms` (`INV-09`). Tier 1 runs online L2 logistic regression with isotonic/Platt calibration; if calibration degrades (`ECE > threshold`) or `NaN`s occur, it falls back deterministically to Tier 0 rules (`INV-12`)."

### 7. Contextual Thompson Bandit, CUSUM Reset & Fill-Rate PI Controller
"Every 30-second window, a contextual Normal-Inverse-Gamma Thompson bandit selects among risk/aggression arms `(gamma_mult, tox_scale)` conditioned on volatility, toxicity, and inventory buckets. A two-sided `CUSUM` monitor over own realized markouts resets bandit posteriors only at clean window boundaries when alpha or regime behavior shifts. A slow PI fill-rate controller gently tightens or widens spreads to keep fills inside `[2, 20]/min` without ever overriding single-sided Glosten-Milgrom toxicity pulls during stress."

### 8. Worst-Case Exposure Accounting & `O(active)` `OrderFSM` (`INV-01`, `INV-08`)
"Latency creates a classic race condition: if you send a cancel for 10 shares and immediately submit a replacement 10 shares, both can fill before the cancel arrives. `RiskGovernor` counts `RESTING + PENDING_NEW + PENDING_CANCEL + PARTIALLY_FILLED` in `in_flight_exposure()` against `Q_max`, enforces hard price collars, token-bucket message limits, cancel-to-fill caps, and an irreversible `HALT` kill switch on hard drawdown (`3%`) or persistent stale/disconnect faults. `OrderFSM` isolates `_active_orders` from bounded `_terminal_orders` (`1024`) and `_seen_exec_ids` (`8192`) so lookup cost stays `O(active)` even across 30-minute episodes."

### 9. Multi-Adversary World & Rival League Design
"Rather than testing on static noise, the arena pits our maker against Poisson/Hawkes self-exciting liquidity plus six distinct adversaries: `InformedTrader` (oracle lookahead after network lag), `MomentumIgnition` (directional sweep + spoof), `QuoteStuffer` (high-rate same-side spoofing), `Sweeper` (multi-level liquidity taker), `LatencyArbitrageur` (fast sniping on fundamental moves), and `ToxicityCamouflage` (disguised mixed flow). We evaluate against 5 baseline/rival makers (`A0..A4` ablations plus `FixedASMM`, `PennyJumper`, etc.) and an unseen `0.05`-tick, `3x`-vol, `2x`-adversary `ood_stress` scenario."

### 10. Tail Latency SLA (`INV-14`) & Clean-Room Verification (`V01–V20`)
"All rolling buffers and toxicity inference run in pre-warmed Numba `@njit` kernels (`NUMBA_CACHE_DIR=/opt/numba_cache`) with zero dynamic allocations on the hot path, hitting `p99 ~ 138 us` (`< 500 us` SLA) and `~59k full Arena events/s` inside Linux Docker. Verification gates `V01–V20` enforce fresh `git clone` Docker builds (`V04`), repeated offline `--cpus=2 --memory=2g --network none` runs (`V05`), uninstrumented perf SLA checks separate from branch coverage (`V07`), AST oracle-leakage bans (`V11`), fresh `code_config_sha256` provenance (`V12`), and number-grounded reports (`V02`)."

---

## Part 2: Answers to the 7 Likely Questions (Plain Spoken Form)

1. **Why analytical AS/GLFT + a pure Risk Governor instead of Deep RL?**
   "Deep RL policies are opaque, sensitive to reward hacking in simulators, and give no mathematical guarantee against breaching inventory or price collars on unseen ticks. Analytical GLFT matches the exact HJB PDE within `0.5%` in the interior, runs in `~67 us` median without PyTorch/GPU overhead, and lets every spread component—inventory skew, toxicity widening, bandit adjustment, PI control—be audited in basis points before passing through an unbypassable `RiskGovernor`."

2. **How do you guarantee zero future leakage (`INV-09`)?**
   "Two structural safeguards plus AST verification: first, strategy packages (`src/aegis/strategy`, `risk`, `oms`, `toxicity`) are AST-checked in `V11` to ban imports from `world`, adversaries, or wall-clock APIs; second, `OnlineToxicityEstimator` captures feature snapshots at quote creation, stores labels in a maturation queue until `now >= fill_ts + 1s`, and property test `test_causal_no_future_leakage_inv09` corrupts future book state with massive jumps after `T` and asserts bit-identical decisions at `T`."

3. **Why does VPIN struggle here and how does your toxicity model improve on it?**
   "VPIN only measures unsigned/bucketed trade imbalance relative to volume, so high balanced flow or disguised camouflage makes it look noisy (`vpin_auc = 0.475` on our training probes). Our Tier-1 model is **side-aligned** (`-1` bid / `+1` ask) over OFI, queue imbalance, Hawkes arrival rate, trade size z-scores, and matured own markouts, trained and calibrated directly on `GLFT` fills (`val_ece_after = 0.0087`)."

4. **How did you prevent cancel-in-flight inventory breaches (`INV-01`)?**
   "Both client-side and exchange-side: in `OrderFSM`, `PENDING_CANCEL` and `PENDING_REPLACE` remain inside `in_flight_exposure()` until an exchange `CANCELLED` or `EXPIRED` ack arrives, so `RiskGovernor` never double-counts freed capacity. On top of that, after our audit caught `A0`/`A1` reaching `51–52` shares without a client governor, we enforced worst-case `inventory + open_qty <= max_position` inside `Arena` itself for **all** agents."

5. **Why does `A5` earn less mean PnL than `A3`/`A4`, and does the bandit actually help?**
   "Honestly: `A5` earns less mean PnL than unthrottled `A3` and `A4` because PI fill-rate regulation and safety widening sacrifice raw passive capture during benign flow to compress inventory risk and tail drawdowns (`max|inv|` stays small and Sharpe improves). And comparing `A4` (bandit on) vs `A3` (bandit off), the bandit effect is roughly neutral/mixed—mean PnL is nearly identical while variance and drawdown move only slightly. We kept those numbers unmasked rather than tuning parameters to force `A5` to rank #1 on mean PnL."

6. **What happened in the PnL reality check (`ood_stress ~95x calm`) and how did you fix it?**
   "Even though accounting conservation held cleanly (`sum(agent_pnl) + fees == 0` to `1e-8`), `b0b0562` had two simulator detachment bugs: `QuoteStuffer` had no `max_inventory` (`+85k` / `-88k`) and posted `POST_ONLY` bids at the opposite touch right after sweeping L1, ratcheting mid up to `$477–$673` (or down to `$0.075` on `A0`, causing raw `s_hat <= 0`), while `NoiseTrader` was unbounded and anchored only on stale mid (`calm mid -> $267` when `A3` pulled). Anchoring `QuoteStuffer` strictly on its own touch, bounding adversary/noise inventories via YAML, adding zero-oracle inventory skew + passive dislocation backstops, and retraining `trainer.py` on GLFT fills eliminated the runaway mid and brought `ood_stress` vs `calm` into line with the `5x` tick size and `3x` volatility."

7. **How ready is this for a live exchange?**
   "Strictly research-ready, not live-trading ready. This is a discrete-event simulator with stylized Poisson/Hawkes arrivals and zero exchange fee tiers, hidden liquidity, or cross-venue routing (`V18=N/A` because live `WsGateway` was dropped from scope). However, `ExchangeGateway` cleanly isolates strategy/OMS from transport, and `ReplayGateway` lets us audit recorded feeds deterministically before any live adapter is wired."

---

## Part 3: Known Weaknesses & Honest Answers (One-Page Summary)

| Known Weakness | Honest Explanation & Evidence |
| :--- | :--- |
| **`A5` < `A3`/`A4` on raw Mean PnL** | Safety/PI throttling (`A5`) deliberately trades raw spread-capture volume for lower inventory exposure and tighter tail drawdowns, rather than chasing unthrottled PnL. |
| **Bandit (`A4` vs `A3`) has modest/neutral benefit** | Across 240 paired episodes, `A4` and `A3` track within ~1–2% on mean PnL and Sharpe; the main protection comes from GLFT skew, calibrated toxicity widening, and `RiskGovernor`. |
| **Weak OOD toxicity generalization** | Under unseen `0.05` tick size (`ood_stress`), pre-fix `b0b0562` toxicity achieved only `test_ood_auc = 0.5662` (`ECE = 0.1466`). Post-fix retraining raised GLFT calibration (`ECE ~0.013`) and clamping `z in [-5, 5]` prevented logit blow-up, though linear features still generalize imperfectly under 5x regime shifts and sparse `1.2%` positive OOD base rates. |
| **Coverage reporting nuance (`V07`)** | `88.82%` (pre-fix `b0b0562`) / `87.91%` (post-fix `wip`) is **combined line+branch coverage** (`coverage.py totals.percent_covered`); strict branch-only coverage (`percent_branches_covered`) is **~75.8%–77.5%**. Both figures are reported side-by-side everywhere rather than hiding behind the higher number. |
| **Test-seed hygiene history** | Earlier development iterations (`P7`–`P11`) tuned/evaluated repeatedly on `[2000..2199]`. After diagnosing the `b0b0562` PnL flaws on `[2000..2199]`, we froze simulator/model changes and switched `seeds_test` to untouched `[3000..3199]`. Note: `task-2351` ran on `609394f` (`[3000..3199]`); afterward, ONLY 1 duplicate barrel import in `src/aegis/agents/__init__.py` (`17b8cb8`), tool/test formatting (`submission_audit.py`), and `finalize.py` (`99b549a`) changed cleanly (zero tuning on `3000..3199`) before the final merged evaluation. |
| **Simulation-only boundary (`V18=N/A`)** | Discrete-event simulator only; no live exchange profitability is claimed. External tournament CLI/`WsGateway` was dropped per scope reduction; `ExchangeGateway` remains clean for future live adapters. |
| **Cold Docker `--no-cache` build time sensitivity** | Offline `docker run` itself finishes cleanly in **`~38–39s`** (`--cpus=2 --memory=2g --network none`). Including cold `docker build --no-cache`, total time was **`144.97s` (< 180s)** at `~1.1 MB/s` PyPI speed, or **`217.75s`** when downloading `llvmlite` (59.7 MB) throttled to `220 kB/s`. |
