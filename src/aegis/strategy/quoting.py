"""Avellaneda-Stoikov and GLFT bounded-inventory quoting kernels + tick rounding.

Invariants (`INV-05`, `INV-10`):
    - Reservation price `r = s_hat - q * gamma * sigma^2 * tau`.
    - AS total spread `gamma * sigma^2 * tau + (2/gamma) * ln(1 + gamma / k)`.
    - GLFT closed form computes exact `delta_b(q)` and `delta_a(q)` in integer lots.
    - Final prices satisfy `bid_price < ask_price`, lie on the `tick_size` grid
      (bid floored, ask ceiled — never tighter than raw offsets), are finite and > 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QuoteTarget:
    """Computed quoting levels and analytical decomposition before risk clamping."""

    bid_price: float | None
    ask_price: float | None
    bid_qty: int
    ask_qty: int
    reservation_price: float
    raw_delta_bid: float
    raw_delta_ask: float


def floor_tick(price: float, tick_size: float) -> float:
    """Round bid price down onto tick grid (`never tighter than computed`)."""
    ticks = max(1, math.floor(price / tick_size + 1e-12))
    return round(ticks * tick_size, 10)


def ceil_tick(price: float, tick_size: float) -> float:
    """Round ask price up onto tick grid (`never tighter than computed`)."""
    ticks = max(1, math.ceil(price / tick_size - 1e-12))
    return round(ticks * tick_size, 10)


def avellaneda_stoikov_offsets(
    *,
    s_hat: float,
    inventory: int,
    sigma: float,
    gamma: float,
    k: float,
    tau_s: float,
) -> tuple[float, float, float]:
    """Return `(reservation_price, delta_bid_from_s, delta_ask_from_s)` for AS 2008."""
    if gamma <= 0.0 or k <= 0.0 or sigma < 0.0 or tau_s < 0.0:
        raise ValueError("AS parameters must satisfy gamma>0, k>0, sigma>=0, tau_s>=0")
    var_t = sigma * sigma * tau_s
    reservation = s_hat - inventory * gamma * var_t
    half_spread = 0.5 * gamma * var_t + (1.0 / gamma) * math.log(1.0 + gamma / k)
    raw_bid = reservation - half_spread
    raw_ask = reservation + half_spread
    return reservation, s_hat - raw_bid, raw_ask - s_hat


def glft_offsets(
    *,
    inventory: int,
    sigma: float,
    gamma: float,
    a_bid: float,
    k_bid: float,
    a_ask: float | None = None,
    k_ask: float | None = None,
) -> tuple[float, float, float]:
    """Compute GLFT asymptotic bounded-inventory half-spreads `(delta_b, delta_a, c)`.

    Uses the Gueant-Lehalle-Fernandez-Tapia (arXiv:1105.3115) closed form for
    integer lot inventory (`Delta = 1`).
    """
    if gamma <= 0.0 or k_bid <= 0.0 or a_bid <= 0.0 or sigma < 0.0:
        raise ValueError("GLFT parameters must satisfy gamma>0, A>0, k>0, sigma>=0")
    a_a = a_bid if a_ask is None else a_ask
    k_a = k_bid if k_ask is None else k_ask
    if a_a <= 0.0 or k_a <= 0.0:
        raise ValueError("GLFT ask intensity parameters must be > 0")

    def _c_term(a_val: float, k_val: float) -> float:
        ratio = 1.0 + gamma / k_val
        base_factor = (gamma * sigma * sigma) / (2.0 * a_val * k_val)
        return math.sqrt(base_factor * (ratio ** (1.0 + k_val / gamma)))

    c_bid = _c_term(a_bid, k_bid)
    c_ask = _c_term(a_a, k_a)

    delta_b = (1.0 / gamma) * math.log(1.0 + gamma / k_bid) + 0.5 * (2 * inventory + 1) * c_bid
    delta_a = (1.0 / gamma) * math.log(1.0 + gamma / k_a) - 0.5 * (2 * inventory - 1) * c_ask
    return delta_b, delta_a, 0.5 * (c_bid + c_ask)


def snap_and_sanitize_quotes(
    *,
    s_hat: float,
    delta_bid: float,
    delta_ask: float,
    inventory: int,
    q_max: int,
    lot_size: int,
    tick_size: float,
    bid_lots: int = 1,
    ask_lots: int = 1,
    collar_ticks: int = 50,
) -> QuoteTarget:
    """Round raw quote offsets onto tick grid with inventory suppression and sanity checks."""
    if not math.isfinite(s_hat) or s_hat <= 0.0:
        raise ValueError(f"s_hat must be finite and > 0, got {s_hat}")
    raw_b = s_hat - max(0.0, delta_bid)
    raw_a = s_hat + max(0.0, delta_ask)

    collar = collar_ticks * tick_size
    min_p = max(tick_size, s_hat - collar)
    max_p = s_hat + collar

    bid_p: float | None = None
    ask_p: float | None = None
    b_qty = max(0, bid_lots) * lot_size
    a_qty = max(0, ask_lots) * lot_size

    if b_qty > 0 and inventory + b_qty <= q_max:
        bid_p = floor_tick(max(min_p, raw_b), tick_size)
    else:
        b_qty = 0

    if a_qty > 0 and inventory - a_qty >= -q_max:
        ask_p = ceil_tick(min(max_p, raw_a), tick_size)
    else:
        a_qty = 0

    if bid_p is not None and ask_p is not None and bid_p >= ask_p:
        # Maintain strict bid < ask without tightening either side past raw offsets
        new_bid = floor_tick(bid_p - tick_size, tick_size)
        if new_bid < bid_p:
            bid_p = new_bid
        if bid_p >= ask_p:
            ask_p = ceil_tick(bid_p + tick_size, tick_size)

    return QuoteTarget(
        bid_price=bid_p,
        ask_price=ask_p,
        bid_qty=b_qty,
        ask_qty=a_qty,
        reservation_price=0.5 * (raw_b + raw_a),
        raw_delta_bid=delta_bid,
        raw_delta_ask=delta_ask,
    )
