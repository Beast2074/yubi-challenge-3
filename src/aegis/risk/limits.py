"""Pure risk-limit helpers: worst-case exposure, price collars, and rate limiters.

Invariants (`INV-01`, `INV-06`):
    - Worst-case long = `inventory + pending_bid_qty` (includes in-flight submits & cancels).
    - Worst-case short = `inventory - pending_ask_qty`.
    - No approved action can permit worst-case exposure outside `[-q_max, q_max]`.
    - Orders outside `[ref_price - collar, ref_price + collar]` are blocked.
    - Simulation-clock token bucket limits orders per second without wall-clock reads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from aegis.core.types import Side


@dataclass(frozen=True, slots=True)
class ExposureSnapshot:
    """Worst-case exposure including confirmed inventory and all un-terminated open qty."""

    inventory: int
    pending_bid_qty: int
    pending_ask_qty: int

    @property
    def worst_case_long(self) -> int:
        """Maximum inventory reachable if all open/pending bids fill."""
        return self.inventory + self.pending_bid_qty

    @property
    def worst_case_short(self) -> int:
        """Minimum inventory reachable if all open/pending asks fill."""
        return self.inventory - self.pending_ask_qty


@dataclass(frozen=True, slots=True)
class TokenBucketState:
    """Deterministic simulation-clock token bucket for order-rate limiting."""

    tokens: float
    last_ts_ns: int
    capacity: float
    rate_per_s: float


def clamp_order_qty_to_qmax(
    *,
    exposure: ExposureSnapshot,
    side: Side,
    proposed_qty: int,
    q_max: int,
) -> int:
    """Clip `proposed_qty` so worst-case exposure stays inside `[-q_max, q_max]`."""
    if proposed_qty <= 0 or q_max <= 0:
        return 0
    if side == Side.BUY:
        headroom = q_max - exposure.worst_case_long
    else:
        headroom = exposure.worst_case_short + q_max
    return max(0, min(proposed_qty, headroom))


def is_within_price_collar(
    *,
    price: float,
    ref_price: float,
    tick_size: float,
    collar_ticks: int,
) -> bool:
    """Return True iff `price` is finite, positive, and within `±collar_ticks` of `ref_price`."""
    if not (math.isfinite(price) and math.isfinite(ref_price) and price > 0.0 and ref_price > 0.0):
        return False
    collar = collar_ticks * tick_size + 1e-9
    return abs(price - ref_price) <= collar


def consume_rate_tokens(
    state: TokenBucketState,
    *,
    ts_sim_ns: int,
    requested: int,
) -> tuple[TokenBucketState, bool]:
    """Advance token bucket to `ts_sim_ns` and atomically try to consume `requested` tokens."""
    if requested <= 0:
        return state, True
    dt_s = max(0.0, (ts_sim_ns - state.last_ts_ns) / 1_000_000_000.0)
    refilled = min(state.capacity, state.tokens + dt_s * state.rate_per_s)
    new_ts = max(state.last_ts_ns, ts_sim_ns)
    if refilled + 1e-12 >= float(requested):
        return TokenBucketState(
            tokens=max(0.0, refilled - float(requested)),
            last_ts_ns=new_ts,
            capacity=state.capacity,
            rate_per_s=state.rate_per_s,
        ), True
    return TokenBucketState(
        tokens=refilled,
        last_ts_ns=new_ts,
        capacity=state.capacity,
        rate_per_s=state.rate_per_s,
    ), False


def cancel_ratio_exceeded(
    *,
    total_cancels: int,
    total_fills: int,
    max_cancel_to_fill_ratio: float,
    grace_cancels: int = 25,
) -> bool:
    """Return True if cancel-to-fill ratio exceeds configured ceiling past warm-up grace."""
    if total_cancels <= grace_cancels:
        return False
    return (float(total_cancels) / float(max(1, total_fills))) > max_cancel_to_fill_ratio
