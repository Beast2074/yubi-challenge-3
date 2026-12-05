"""Fair-value estimation (microprice + ridge alpha) and jump-robust EWMA volatility.

Invariants:
    - `compute_microprice` always lies strictly inside `[best_bid, best_ask]` when both exist.
    - `FairValueEstimator` damps wide-spread / one-sided book gaps via inverse-variance weighting.
    - Drift `alpha` is clamped within a finite collar (`max_alpha_ticks * tick_size`).
    - Volatility `sigma_hat` (in absolute price units / sqrt(s)) is strictly positive and finite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from aegis.core.types import BookSnapshot
from aegis.strategy.features import FeatureVector


def compute_microprice(snap: BookSnapshot, fallback_price: float) -> float:
    """Compute L1 volume-weighted microprice from top-of-book snapshot."""
    if snap.bids and snap.asks:
        bid_p, bid_q = snap.bids[0].price, snap.bids[0].qty
        ask_p, ask_q = snap.asks[0].price, snap.asks[0].qty
        tot = bid_q + ask_q
        if tot > 0:
            return (bid_p * ask_q + ask_p * bid_q) / tot
        return 0.5 * (bid_p + ask_p)
    if snap.bids:
        return snap.bids[0].price
    if snap.asks:
        return snap.asks[0].price
    return fallback_price


@dataclass(frozen=True, slots=True)
class FairValueEstimate:
    """Output of fair-value and volatility estimators."""

    microprice: float
    alpha: float
    s_hat: float
    sigma_hat: float
    jump_detected: bool


class FairValueEstimator:
    """Causal fair-value (`microprice + ridge alpha`) and EWMA/bipower volatility estimator."""

    def __init__(
        self,
        *,
        tick_size: float = 0.01,
        initial_price: float = 100.0,
        vol_halflife_events: int = 200,
        ridge_weights: tuple[float, float, float, float] = (0.35, 0.25, 0.15, 0.25),
        max_alpha_ticks: float = 1.5,
        initial_sigma_abs: float = 0.01,
    ) -> None:
        self.tick_size = float(tick_size)
        self.last_price = float(initial_price)
        self._decay = math.exp(-math.log(2.0) / max(1, vol_halflife_events))
        self.ridge_weights = ridge_weights
        self.max_alpha_ticks = float(max_alpha_ticks)

        self._prev_mid: float | None = None
        self._prev_ts_ns: int = 0
        self._prev_abs_ret_scaled: float = abs(initial_sigma_abs)
        self._ewma_var: float = max(1e-10, initial_sigma_abs * initial_sigma_abs)
        self._bipower_var: float = self._ewma_var

    def update(self, snap: BookSnapshot, features: FeatureVector) -> FairValueEstimate:
        """Update volatility on event clock and compute `s_hat = microprice + alpha`."""
        raw_micro = compute_microprice(snap, self.last_price)
        if snap.bids and snap.asks:
            spread = max(self.tick_size, snap.asks[0].price - snap.bids[0].price)
            anchor_w = min(1.0, (4.0 * self.tick_size / spread) ** 2)
        else:
            anchor_w = 0.02
        micro = (1.0 - anchor_w) * self.last_price + anchor_w * raw_micro
        self.last_price = micro

        jump_detected = False
        if snap.bids and snap.asks:
            if self._prev_mid is not None and snap.ts_sim_ns > self._prev_ts_ns:
                dt_s = max(1e-3, (snap.ts_sim_ns - self._prev_ts_ns) / 1_000_000_000.0)
                d_price = micro - self._prev_mid
                r_scaled = d_price / math.sqrt(dt_s)
                inst_std = math.sqrt(self._ewma_var)
                jump_detected = abs(r_scaled) > 3.5 * max(1e-6, inst_std)

                bp_sample = (math.pi / 2.0) * abs(r_scaled) * self._prev_abs_ret_scaled
                self._bipower_var = (
                    self._decay * self._bipower_var + (1.0 - self._decay) * bp_sample
                )
                if not jump_detected:
                    self._ewma_var = self._decay * self._ewma_var + (1.0 - self._decay) * (
                        r_scaled * r_scaled
                    )
                self._prev_abs_ret_scaled = abs(r_scaled)
            self._prev_mid = micro
            self._prev_ts_ns = snap.ts_sim_ns

        active_var = self._bipower_var if jump_detected else self._ewma_var
        sigma_hat = max(0.25 * self.tick_size, min(50.0 * self.tick_size, math.sqrt(active_var)))

        w0, w1, w2, w3 = self.ridge_weights
        raw_alpha_ticks = (
            w0 * features.ofi_norm
            + w1 * features.queue_imb_l1
            + w2 * features.queue_imb_l3
            + w3 * features.trade_imb_ewma
        )
        clamped_ticks = max(-self.max_alpha_ticks, min(self.max_alpha_ticks, raw_alpha_ticks))
        alpha = clamped_ticks * self.tick_size
        s_hat = max(self.tick_size, micro + alpha)
        return FairValueEstimate(
            microprice=micro,
            alpha=s_hat - micro,
            s_hat=s_hat,
            sigma_hat=sigma_hat,
            jump_detected=jump_detected,
        )
