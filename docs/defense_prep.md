# AEGIS-MM Technical Defense Preparation Notes

## 1. Analytical Optimal Control (Avellaneda-Stoikov & GLFT)
- **Why GLFT + AS over Deep RL?**
  - Closed-form bounded-inventory quoting matches the backward HJB matrix-exponential solution `scipy.linalg.expm(M * tau) @ ones` to `< 3%` in the long-horizon interior (`c * k < 0.25`, `|q| <= Q/4`, `tau_s >= 180s`, proven by `INV-10`), while guaranteeing smooth monotonic skew up to the hard inventory bound `Q_max`.
  - Unlike end-to-end RL policies, every spread and skew component (`gamma`, `sigma`, `(A, k)`, Glosten-Milgrom toxicity widening, bandit arm multiplier, and PI fill-rate feedback) decomposes additively into auditable basis points / ticks before passing through the pure `RiskGovernor`.

## 2. Adverse-Selection Modeling & Leakage Prevention
- **Markout-Labelled Logistic Toxicity vs. VPIN:**
  - VPIN correlates predominantly with contemporaneous volume and volatility spikes (`vpin_auc = 0.475` on our training probes).
  - AEGIS-MM snapshots market features strictly at **quote submission time** (`OrderFSM` + `record_submitted_order`) and appends training examples to a causal maturation queue (`PendingMaturedSample`) released only when `ts_ns >= fill_ts_ns + toxicity_horizon_ms` (`INV-09`).
  - Features are directionalized by fill side (`-1` bid / `+1` ask) and standardized inputs are clamped to `[-5, 5]` so multi-regime jumps (such as `5x` tick size in `ood_stress`) cannot explode logistic logits.
  - On train seeds, Tier-1 online logistic regression reaches `AUC = 0.5792` vs offline `HistGradientBoostingClassifier` Tier-2 teacher `AUC = 0.5927`, confirming low linear-model approximation loss without heavy runtime dependencies (`scikit-learn` / `scipy` omitted from runtime Docker image).
  - If rolling 10-bin ECE exceeds threshold or numeric instability (`NaN`/`Inf`) occurs, `OnlineToxicityEstimator` falls back deterministically to rule-based Tier 0 (`INV-12`).

## 3. Worst-Case Inventory Bound (`INV-01`) & Concurrency
- **How `Q_max` stays zero-violation across 1,600 held-out episodes & 3x stress:**
  - Exchange cancel latency is non-zero; an order marked `PENDING_CANCEL` may still fill on the exchange before cancellation lands.
  - `RiskGovernor` computes long exposure as `inv + open_buy_qty(RESTING + PENDING_NEW + PENDING_CANCEL)` and short exposure analogously, while protecting untouched valid resting orders from false cancellation churn.
  - `OrderFSM` tracks `_active_orders` in O(active) time and bounds `_terminal_orders` (`1024` LRU) and `_seen_exec_ids` (`8192` FIFO set) so 30-minute episodes with high message churn maintain O(1) amortized decision latency (`policy_step_p99 = 136.63 us` in Linux Docker, well below `500 us`).

## 4. Honest Trade-Offs Observed in Evaluation
- **Why `A5` leads Sharpe (`0.6312`), Median PnL (`81.85`), 1s Markout (`+0.1179`), and Lowest Drawdown (`0.3902%`) while trailing `A3`/`A4` in `quote_stuffing` tail mean:**
  - Under benign high-volume flow (`quote_stuffing`), unthrottled quoting captures extra raw spread rebates from extreme bursts at the cost of higher episodic variance (`std_pnl = 2368` for `A3`/`A4` vs `1539` for `A5`) and worse worst-case drawdown (`0.5545%` vs `0.3902%`).
  - Because markout-aware pull and Thompson sampling prioritize adversarial tail protection and drawdowns, paired mean difference reflects that variance reduction while paired **median** PnL remains positive across all ablations (`A5 - A0: +125.86`, `A5 - A2: +7.79`, `A5 - A3: +0.44`, `A5 - A4: +0.32`).

## 5. Multi-Maker League Context
- Inside the 6-maker simultaneous arena (`SymmetricMM`, `FixedASMM`, `PennyJumper`, `TightSpreadRivalMM`, `SkewedRivalMM`, `aegis_a5`), uninformed tight quoters suffer severe negative PnL (`SymmetricMM: -24.57`, `TightSpreadRivalMM: -8.17`), while `aegis_a5` maintains positive mean PnL (`+6.34`), lowest average inventory (`1.82`), and clean positive 1s markout (`+0.03848`). `FixedASMM` achieves higher win variance across calm single-regime seeds via wider static spreads, while `AEGIS-MM` avoids inventory accumulation under adverse informed sweeps.

## 6. Determinism, Replay & Scope Boundary
- Every event executes over `PCG64` hierarchical `SeedSequence` streams and an append-only SHA-256 chained `EventJournal`. `ReplayGateway` supports both `EXACT` and strict queue-conservative `CONSERVATIVE` fill audits (`conservative_fills <= exact_fills`).
- External tournament adapters (`WsGateway`, `Codec`, `websockets`) were excluded per scope change (`V18 = N/A`), while the `ExchangeGateway` protocol remains cleanly decoupled so a live connector can be slotted in without altering strategy, risk, or OMS code.

## 7. Optuna CMA-ES Red-Team Hardening Audit (Phase P9)
- Running 24-trial Optuna `CmaEsSampler` strictly on `seeds_val` discovered a harsh concurrent attack regime (`base_vol=0.0423`, `informed=0.132`, `jump=0.293`, `mom=0.260`, `stuffer=0.219`, `sweeper=0.205`). Even without retraining, `A5` maintained zero `Q_max` violations and outperformed baseline `A2` on both validation and held-out test (`856.03` vs `749.04`, 1s markout `+0.03501` vs `+0.01866`).
- Retraining strictly on `seeds_train` with the worst-case profile included lifted tail protection (`val worst_pnl: -83.90 -> +178.88`, `heldout worst_pnl: +125.46 -> +406.86`, `val DD: 0.1176% -> 0.0799%`), while our pre-registered validation selection criterion (`objective_score = mean_pnl - 250 * worst_dd_pct`) kept the default committed weights (`898.14 > 708.04`) and recorded full before/after numbers transparently in `artifacts/full/redteam.json`.
