# AI Assistance Audit Log

This file records genuine defects, incorrect assumptions, or flawed logic introduced during development, how each issue was caught, its root cause fix, and the automated test that guards against regression.

## Incident 1 (Phase P1): Unjournaled Agent Registration Caused Replay `state_hash` Mismatch
- **What was generated:** In `src/aegis/exchange/engine.py`, `Arena.register_agent()` initialized `self.accounts[agent_id] = ExchangeAccount()` purely in memory without appending an event to `EventJournal`, while `replay_journal()` in `src/aegis/exchange/journal.py` only added entries to its reconstructed `accounts` map inside `apply_fills_to_accounts()`.
- **Why it was wrong:** Any participant registered in an episode that experienced zero fills (e.g., an idle rival or a single-sided quoting sequence) existed with zero balance in `Arena.accounts` (included in `compute_exchange_state_hash`) but did not exist in `replay_journal()`'s `accounts`, breaking event-sourced state equivalence (`INV-04`).
- **How it was detected:** The Hypothesis property test `test_arena_determinism_and_journal_replay` (`INV-04`, 500 examples) discovered and shrunk a 15-order counterexample where only `"mm"` submitted resting bids (`0` fills) while `"noise_1"`, `"noise_2"`, and `"informed"` were registered but inactive.
- **Fix:** Emitted a canonical `REGISTER_AGENT` record in `EventJournal` when `Arena.register_agent()` first creates an account, and handled `REGISTER_AGENT` in `replay_journal()`.
- **Regression guard:** `test_zero_fill_registered_agents_replay_state_hash` in `tests/unit/test_exchange.py` and `test_arena_determinism_and_journal_replay` (`INV-04`) in `tests/property/test_exchange_invariants.py`.

## Incident 2 (Phase P2): Simultaneous Callback Scheduling Masked Adverse-Selection Markouts
- **What was generated:** In `src/aegis/agents/arena_sim.py` and `tests/adversarial/test_adversaries.py`, periodic callbacks for the market maker, passive LP, and adversaries were scheduled at identical timestamps (`t = 0, 100ms, 200ms, ...`), while `_seed_initial_book()` left static orders resting for the entire episode.
- **Why it was wrong:** Because the adversary's latency (`35–120 us`) was shorter than the market maker's latency (`300 us`), the adversary hit the stale quote at `t + 100us`, and `200us` later the market maker's pre-trade stale quote arrived and overwrote the post-trade touch back to `100.00`, suppressing price discovery and making markouts artificially positive.
- **How it was detected:** `tests/adversarial/test_adversaries.py` failed on 5 of 6 adversaries (`mean_mo = +0.0036` to `+0.010`), and inspecting per-fill diagnostics revealed `mid1s = 100.0000` pinned despite `fv+1s = 100.12`.
- **Fix:** Staggered agent wakeup phases deterministically across `[0, step_ns)` in `arena_sim.py` and `test_adversaries.py`, and cancelled bootstrap seed liquidity at `t = 500ms`.
- **Regression guard:** `tests/adversarial/test_adversaries.py` verifying every adversary produces strictly negative 1s markout with 95% bootstrap CI excluding zero.


## Incident 3 (Phases P5–P7): `OrderFSM` `O(N_total)` Scan, 1-Tick `s_hat` Negative Clamp, and Uptime-Floor Masking in `ood_stress`
- **What was observed:**
  1. `OrderFSM.active_orders()` iterated all historical orders (`O(N_total)`), slowing 1,800s stress episodes to `122.25s`.
  2. Extreme simulated downward price moves drove `microprice` to the `1 * tick_size` floor while `alpha` was slightly negative (`s_hat = -0.003 <= 0`), failing `s_hat > 0` strategy parity sanity checks.
  3. `FillRatePIController.enforce_uptime_floor()` checked `rolling_uptime < 0.70` unconditionally, overriding Glosten-Milgrom single-side protective pulls during `ood_stress` even while the agent was already executing 400+ fills/min.
- **Root-Cause Fixes:**
  1. Partitioned `OrderFSM` into `_active_orders` + bounded `_terminal_orders` (`1024`) + bounded `_seen_exec_ids` (`8192`), cutting 1,800s episode runtime by `5.1x` (`23.97s`).
  2. Enforced `s_hat = max(self.tick_size, raw_micro + alpha)` in `src/aegis/strategy/fairvalue.py`.
  3. Gated `enforce_uptime_floor()` on actual fill starvation (`last_fill_rate_per_min < lo_rate or rolling_uptime < 0.35`) in `src/aegis/strategy/bandit.py`.
- **Regression guards:** `test_fairvalue_clamps_s_hat_strictly_above_zero_at_one_tick_floor` (`tests/unit/test_strategy_parity.py`), `test_risk_oms_invariants.py`, and `tests/unit/test_adaptation.py`.


## Incident 4 (PnL Reality Audit): `QuoteStuffer` Opposite-Touch Ratchet, Unanchored `NoiseTrader`, and Missing Arena Position Limits
- **What was observed:** Diagnostic decomposition on `200 x 8 x 1800s` runs (`fallback` tag `b0b0562`) confirmed exact zero-sum cash/inventory conservation (`sum(pnl) + fees == 0` to `<= 1e-8`), yet revealed extreme artificial price detachment:
  - In `ood_stress` (`V_T = 96.81`), `QuoteStuffer` had no position cap (`inv` reached `+85,110` / `-88,151`) and placed `POST_ONLY` bids at `view.best_ask` right after an IOC sweeping `L1`, ratcheting `mid` to `$477.68` (`A5`) / `$673.48` (`A3`) or `$0.075` (`A0`, causing raw `microprice + alpha <= 0` in P7).
  - Even in `calm` (`seed=2015`, no `QuoteStuffer`), unbounded `NoiseTrader` (`+7,570` shares) anchored solely to `last_mid_price` while `A3` pulled quotes (`21%` uptime), drifting `mid` to `$267.39` (`pnl@mid = $8,371.61` vs `pnl@V_0 = $2.36`) and inflating `A3` mean PnL `15x` over `A2`.
  - Without exchange-side position caps in `Arena`, latency between `CancelAction` and resting fills pushed `A0` (`45/240` pairs) and `A1` (`20/240` pairs) to `max|q| = 51..52`.
- **Root-Cause Fixes:**
  1. Anchored `QuoteStuffer` spoof layers strictly on the same-side touch (never resting at the opposite touch) and added YAML-validated `max_inventory` (`80`) unwinding.
  2. Added YAML-validated `max_inventory` (`150`) and zero-oracle `inv_skew` (`0.35`) to `NoiseTrader`, plus a passive dislocation backstop (`+/-6` ticks from `V_{t+L}`) and `max_inventory` caps (`300`) to `InformedTrader` / `LatencyArbitrageur`.
  3. Enforced worst-case exchange position limits (`inventory + open_qty <= limit`) in `Arena._handle_submit` and `_handle_replace` (`O(1)` `OrderBook.open_qty`) for every participant.
- **Regression guards:** `test_arena_enforces_hard_position_limit_for_all_agents_and_replace` and `test_a0_a1_and_world_participants_respect_exchange_position_caps` in `tests/unit/test_exchange.py`.

## Incident 5 (Toxicity Training Audit): Round-1 Probe Covariate Shift & Deadzoned Glosten-Milgrom Baseline
- **What was observed:** Retraining `configs/agents/toxicity_weights.json` on the fixed simulator exposed two defects in `src/aegis/toxicity/trainer.py` and `src/aegis/strategy/policy.py`:
  1. `trainer.py` pooled `10,783` tight `1`-tick `SymmetricMM` Round-1 fills (`44.6%` positive rate) with only `2,553` wide `GLFT` Round-2 fills (`8.7%-11.9%` positive rate), dropping out-of-sample `GLFT` linear AUC to `0.483`.
  2. `policy.py` hardcoded `max(0.0, p - 0.30)` and `configs/quick.yaml` set `theta_pull = 0.65`, while properly calibrated `GLFT` probabilities lie in `[0.02, 0.36]`, making `A3` bit-for-bit identical to `A2` (`0.023805 == 0.023805`) on `toxicity_camouflage`.
- **Root-Cause Fixes:** Fitted Round-2 logistic & calibration directly on `GLFT` fills (`r2_seeds = 200..299`, raising validation `tier1_auc` to `0.6231`, `ece_after = 0.0087`), replaced the `0.30` deadzone with `PolicyConfig.tox_baseline_p = 0.12`, and aligned `theta_pull = 0.22` / `theta_resume = 0.15` on `seeds_val`.
- **Regression guards:** `tests/adversarial/test_toxicity_camouflage.py` and `tests/unit/test_toxicity.py`.

## Incident 6 (Verification Audit): `V07` Coverage Threshold Lowered to `75%` Instead of Spec `85%`
- **What was generated:** In commit `57adac3` (Phase P7), `check_v07_tests_and_coverage()` in `src/aegis/tools/verify_checks.py` lowered the coverage gate to `if pct < 75.0:` instead of the specification's `>= 85.0%`, allowing `84.19%` combined line+branch coverage in `P11` to report `PASS`.
- **How it was detected:** Final P11 verification audit comparing `verify_checks.py` (`git log -p -S "75.0"`) against the specification's `>= 85%` requirement and `coverage.py totals` (`percent_covered` vs `percent_branches_covered`).
- **Fix:** Restored the `pct < 85.0` failure threshold in `verify_checks.py` (`b0b0562`), added real unit/gate coverage (`tests/unit/test_all_verify_gates_fail_proofs.py`, `test_audit_checks_and_behaviors.py`), and explicitly labeled both combined line+branch (`88.45%`) and branch-only (`76.55%`) percentages in `V07`, `README.md`, and `SUBMISSION.md`.
- **Regression guard:** `test_every_check_v01_to_v20_fails_on_broken_inputs` in `tests/unit/test_all_verify_gates_fail_proofs.py` verifying `V07` fails with `"< 85.0%"` when coverage drops below `85%`.
