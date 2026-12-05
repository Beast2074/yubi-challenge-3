# AEGIS-MM

**A toxicity-aware, self-adapting, risk-governed market-making agent with an adversarial discrete-event evaluation arena.**

> Status: **Phase P0 (Scaffold)** — deterministic environment, strict dependency pinning, configuration validation, and verification framework initialized.

## One-Command Run

<!-- RUN_COMMAND -->
```bash
docker build -t aegis . && docker run --rm aegis
```
<!-- /RUN_COMMAND -->

- Expected runtime: `< 120 s` (under `--cpus=2 --memory=2g --network none` once simulation & evaluation phases complete).
- Outputs: structured logs and run summaries under `artifacts/quick/`.

## Architecture

```mermaid
flowchart LR
    GW["Gateway (Sim / Replay / Fault Injection)"] --> SEQ["Sequencer & O(1) Features"]
    SEQ --> EST["Fair Value, Volatility, (A,k) & Toxicity"]
    EST --> POL["Pure Strategy Policy (GLFT + Premium + Bandit)"]
    POL --> GOV["Pure Risk Governor & Kill Switch"]
    GOV --> OMS["Idempotent OMS & Ledger"]
    OMS --> GW
```

## Make Targets

| Target | Purpose |
| --- | --- |
| `make run` | Build and run the quick end-to-end Docker container |
| `make run-local` | Run the quick config locally inside `.venv` |
| `make test` | Run fast unit, property, differential, and integration tests |
| `make test-full` | Run full test suite with 500+ Hypothesis examples and coverage |
| `make lint` | Run `ruff check`, `ruff format --check`, and `mypy --strict src` |
| `make check` | Run `lint` + fast `pytest -q` |
| `make verify` | Run the verification suite (`V01`–`V20`, `V18=N/A`) |
| `make clean` | Remove Python, test, and verification caches |

*(On Windows without `make`, run `.venv\Scripts\python -m aegis.tools.tasks <target>`.)*

## Repository Map

- `src/aegis/` — Core types, config, RNG, clock, hashing, exchange, world, strategy, risk, OMS, gateway, evaluation, observability, CLI, and tooling (`verify.py`, `tasks.py`).
- `tests/` — Unit, property-based (`hypothesis`), differential, integration, adversarial, and performance tests.
- `configs/` — YAML scenarios, risk/agent/eval configurations, and optional hash-pinned lockfiles under `configs/locks/`.
- `artifacts/` — Committed full-benchmark summaries (`artifacts/full/`) and gitignored quick/verification outputs.
- `dashboard/` — Static HTML/Plotly.js results explorer populated solely from `artifacts/`.
- `docs/` — Design decisions (`design_decisions.md`), AI audit log (`ai_audit_notes.md`), and defense notes.

## Limitations & Scope Note

- This is a simulation study; no live exchange profitability is claimed.
- External tournament integration (`WsGateway`, `Codec`, mock tournament server) is out of scope for this build (`V18` marked `N/A`); the `ExchangeGateway` interface remains clean so a live gateway could be added later.
