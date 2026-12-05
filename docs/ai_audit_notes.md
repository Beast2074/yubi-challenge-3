# AI Assistance Audit Log

This file records genuine defects, incorrect assumptions, or flawed logic introduced during development, how each issue was caught, its root cause fix, and the automated test that guards against regression.

## Incident 1 (Phase P1): Unjournaled Agent Registration Caused Replay `state_hash` Mismatch
- **What was generated:** In `src/aegis/exchange/engine.py`, `Arena.register_agent()` initialized `self.accounts[agent_id] = ExchangeAccount()` purely in memory without appending an event to `EventJournal`, while `replay_journal()` in `src/aegis/exchange/journal.py` only added entries to its reconstructed `accounts` map inside `apply_fills_to_accounts()`.
- **Why it was wrong:** Any participant registered in an episode that experienced zero fills (e.g., an idle rival or a single-sided quoting sequence) existed with zero balance in `Arena.accounts` (included in `compute_exchange_state_hash`) but did not exist in `replay_journal()`'s `accounts`, breaking event-sourced state equivalence (`INV-04`).
- **How it was detected:** The Hypothesis property test `test_arena_determinism_and_journal_replay` (`INV-04`, 500 examples) discovered and shrunk a 15-order counterexample where only `"mm"` submitted resting bids (`0` fills) while `"noise_1"`, `"noise_2"`, and `"informed"` were registered but inactive.
- **Fix:** Emitted a canonical `REGISTER_AGENT` record in `EventJournal` when `Arena.register_agent()` first creates an account, and handled `REGISTER_AGENT` in `replay_journal()`.
- **Regression guard:** `test_zero_fill_registered_agents_replay_state_hash` in `tests/unit/test_exchange.py` and `test_arena_determinism_and_journal_replay` (`INV-04`) in `tests/property/test_exchange_invariants.py`.
