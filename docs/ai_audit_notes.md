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
