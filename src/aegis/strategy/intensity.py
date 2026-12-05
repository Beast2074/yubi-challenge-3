"""Online Bayesian-shrunk `(A, k)` fill-intensity estimator for `lambda(delta) = A exp(-k delta)`.

Invariants:
    - Fixed O(B) memory over discrete quote-depth exposure bins.
    - Estimates `(A, k)` are strictly positive, finite, and bounded.
      (`A` in `[A_min, A_max]`, `k` in `[k_min, k_max]`).
    - Small sample sizes shrink smoothly toward `(A_prior, k_prior)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class IntensityEstimate:
    """Estimated fill intensity parameters `(A, k)` in per-second / per-price-unit units."""

    a_bid: float
    k_bid: float
    a_ask: float
    k_ask: float


class SideIntensityEstimator:
    """Binned EWMA Poisson MLE estimator with Gamma/Gaussian Bayesian shrinkage."""

    def __init__(
        self,
        *,
        a_prior: float = 2.0,
        k_prior: float = 40.0,
        prior_dwell_s: float = 20.0,
        k_prior_precision: float = 0.05,
        ewma_decay: float = 0.995,
        bin_width: float = 0.01,
        n_bins: int = 16,
        k_grid: np.ndarray | None = None,
    ) -> None:
        self.a_prior = float(a_prior)
        self.k_prior = float(k_prior)
        self._alpha0 = self.a_prior * float(prior_dwell_s)
        self._beta0 = float(prior_dwell_s)
        self._k_prec = float(k_prior_precision)
        self.ewma_decay = float(ewma_decay)
        self.bin_width = float(bin_width)
        self.n_bins = int(n_bins)

        self._deltas = (np.arange(n_bins, dtype=np.float64) + 0.5) * self.bin_width
        self._fills = np.zeros(n_bins, dtype=np.float64)
        self._dwell = np.zeros(n_bins, dtype=np.float64)

        self._k_grid = (
            k_grid
            if k_grid is not None
            else np.geomspace(max(1.0, self.k_prior * 0.25), self.k_prior * 4.0, 25)
        )
        self._exp_kd = np.exp(-np.outer(self._k_grid, self._deltas))

    def observe(self, *, depth_price: float, filled: bool, dwell_s: float) -> None:
        """Record one quote-depth exposure interval `(delta, filled, dwell_s)`."""
        if dwell_s <= 0.0 or not math.isfinite(dwell_s):
            return
        d = max(0.0, float(depth_price))
        bin_idx = min(self.n_bins - 1, int(d / self.bin_width))
        self._fills *= self.ewma_decay
        self._dwell *= self.ewma_decay
        self._dwell[bin_idx] += dwell_s
        if filled:
            self._fills[bin_idx] += 1.0

    def estimate(self) -> tuple[float, float]:
        """Return regularized MLE `(A_hat, k_hat)` across depth bins."""
        total_fills = float(np.sum(self._fills))
        if total_fills < 1.0:
            return self.a_prior, self.k_prior

        # Evaluate profile log-likelihood over candidate k grid in O(G * B)
        denom = self._beta0 + self._exp_kd @ self._dwell
        a_cand = (self._alpha0 + total_fills) / np.maximum(1e-9, denom)
        k_term = -self._k_grid * float(np.dot(self._fills, self._deltas))
        ll = (
            (self._alpha0 + total_fills) * np.log(np.maximum(1e-9, a_cand))
            + k_term
            - a_cand * denom
            - 0.5 * self._k_prec * ((self._k_grid - self.k_prior) / max(1.0, self.k_prior)) ** 2
        )
        best_idx = int(np.argmax(ll))
        best_k = float(self._k_grid[best_idx])
        best_a = max(0.05, min(200.0, float(a_cand[best_idx])))
        return best_a, best_k


class IntensityEstimator:
    """Independent per-side `(A, k)` intensity estimator."""

    def __init__(
        self,
        *,
        tick_size: float = 0.01,
        a_prior: float = 2.0,
        k_prior_per_tick: float = 0.4,
        prior_dwell_s: float = 20.0,
    ) -> None:
        k_prior_price = k_prior_per_tick / max(1e-9, tick_size)
        self.bid = SideIntensityEstimator(
            a_prior=a_prior,
            k_prior=k_prior_price,
            prior_dwell_s=prior_dwell_s,
            bin_width=tick_size,
        )
        self.ask = SideIntensityEstimator(
            a_prior=a_prior,
            k_prior=k_prior_price,
            prior_dwell_s=prior_dwell_s,
            bin_width=tick_size,
        )

    def estimate(self) -> IntensityEstimate:
        """Return current per-side `(A, k)` estimates."""
        ab, kb = self.bid.estimate()
        aa, ka = self.ask.estimate()
        return IntensityEstimate(a_bid=ab, k_bid=kb, a_ask=aa, k_ask=ka)
