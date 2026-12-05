"""Pure-function Kill-Switch Finite State Machine (NORMAL / DEFENSIVE / HALT).

Invariants (`INV-02`, `INV-07`):
    - Drawdown `>= drawdown_hard_pct` or unrecoverable fault transitions irreversibly to `HALT`.
    - `HALT` can never self-heal back to `NORMAL` or `DEFENSIVE` within an episode.
    - Stale market data (`> stale_data_ms`), disconnect, or soft drawdown triggers `DEFENSIVE`,
      requiring fresh connected state plus cooldown hysteresis before returning to `NORMAL`.
"""

from __future__ import annotations

from dataclasses import dataclass

from aegis.core.config import RiskConfig
from aegis.core.types import KillSwitchState


@dataclass(frozen=True, slots=True)
class KillSwitchSnapshot:
    """Immutable kill-switch state carried across decision steps."""

    state: KillSwitchState
    peak_equity: float
    current_equity: float
    drawdown_pct: float
    defensive_since_ns: int
    last_healthy_ns: int
    halt_reason: str | None = None
    defensive_reason: str | None = None


def initial_kill_switch(starting_capital: float) -> KillSwitchSnapshot:
    """Construct initial healthy `NORMAL` kill-switch state."""
    return KillSwitchSnapshot(
        state=KillSwitchState.NORMAL,
        peak_equity=float(starting_capital),
        current_equity=float(starting_capital),
        drawdown_pct=0.0,
        defensive_since_ns=0,
        last_healthy_ns=0,
        halt_reason=None,
        defensive_reason=None,
    )


def step_kill_switch(
    prev: KillSwitchSnapshot,
    *,
    ts_sim_ns: int,
    equity: float,
    starting_capital: float,
    last_market_data_ns: int,
    connected: bool,
    reconciliation_ok: bool,
    config: RiskConfig,
    defensive_cooldown_ns: int = 2_000_000_000,
) -> KillSwitchSnapshot:
    """Compute next `KillSwitchSnapshot` strictly deterministically in `ts_sim_ns`."""
    peak = max(prev.peak_equity, equity)
    scale = max(1e-6, starting_capital)
    drawdown_pct = max(0.0, (peak - equity) / scale * 100.0)

    # Irreversible HALT latch (INV-07)
    if prev.state == KillSwitchState.HALT:
        return KillSwitchSnapshot(
            state=KillSwitchState.HALT,
            peak_equity=peak,
            current_equity=equity,
            drawdown_pct=drawdown_pct,
            defensive_since_ns=prev.defensive_since_ns,
            last_healthy_ns=prev.last_healthy_ns,
            halt_reason=prev.halt_reason,
            defensive_reason=prev.defensive_reason,
        )

    if drawdown_pct >= config.drawdown_hard_pct:
        return KillSwitchSnapshot(
            state=KillSwitchState.HALT,
            peak_equity=peak,
            current_equity=equity,
            drawdown_pct=drawdown_pct,
            defensive_since_ns=prev.defensive_since_ns or ts_sim_ns,
            last_healthy_ns=prev.last_healthy_ns,
            halt_reason=f"hard_drawdown:{drawdown_pct:.3f}%>={config.drawdown_hard_pct:.3f}%",
            defensive_reason=prev.defensive_reason,
        )

    stale_ns = config.stale_data_ms * 1_000_000
    is_stale = (ts_sim_ns - last_market_data_ns) > stale_ns
    soft_breach = drawdown_pct >= config.drawdown_soft_pct

    trigger_reasons: list[str] = []
    if not connected:
        trigger_reasons.append("disconnected")
    if is_stale:
        trigger_reasons.append("stale_market_data")
    if not reconciliation_ok:
        trigger_reasons.append("reconciliation_mismatch")
    if soft_breach:
        trigger_reasons.append(f"soft_drawdown:{drawdown_pct:.3f}%")

    if trigger_reasons:
        return KillSwitchSnapshot(
            state=KillSwitchState.DEFENSIVE,
            peak_equity=peak,
            current_equity=equity,
            drawdown_pct=drawdown_pct,
            defensive_since_ns=ts_sim_ns
            if prev.state != KillSwitchState.DEFENSIVE
            else prev.defensive_since_ns,
            last_healthy_ns=prev.last_healthy_ns,
            halt_reason=None,
            defensive_reason=",".join(trigger_reasons),
        )

    # Recovery path from DEFENSIVE -> NORMAL after cooldown and healthy dwell
    if prev.state == KillSwitchState.DEFENSIVE:
        elapsed = ts_sim_ns - prev.defensive_since_ns
        if elapsed < defensive_cooldown_ns:
            return KillSwitchSnapshot(
                state=KillSwitchState.DEFENSIVE,
                peak_equity=peak,
                current_equity=equity,
                drawdown_pct=drawdown_pct,
                defensive_since_ns=prev.defensive_since_ns,
                last_healthy_ns=ts_sim_ns,
                halt_reason=None,
                defensive_reason=f"cooldown:{elapsed}/{defensive_cooldown_ns}",
            )

    return KillSwitchSnapshot(
        state=KillSwitchState.NORMAL,
        peak_equity=peak,
        current_equity=equity,
        drawdown_pct=drawdown_pct,
        defensive_since_ns=0,
        last_healthy_ns=ts_sim_ns,
        halt_reason=None,
        defensive_reason=None,
    )
