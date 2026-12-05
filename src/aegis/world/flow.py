"""Poisson and Hawkes self-exciting arrival process generators.

Invariants:
    - All arrival times are strictly increasing and bounded within `[0, horizon_ns]`.
    - Hawkes process enforces stability (`alpha < beta`, branching ratio `alpha / beta < 1`).
    - All randomness derives from a caller-provided `numpy.random.Generator(PCG64)`.
"""

from __future__ import annotations

import math

import numpy as np

NS_PER_SECOND = 1_000_000_000


def generate_poisson_arrivals_ns(
    rate_per_sec: float,
    horizon_ns: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate homogeneous Poisson arrival timestamps in integer nanoseconds."""
    if rate_per_sec < 0.0 or not math.isfinite(rate_per_sec):
        raise ValueError(f"rate_per_sec must be finite and >= 0, got {rate_per_sec}")
    if horizon_ns <= 0 or rate_per_sec == 0.0:
        return np.empty(0, dtype=np.int64)

    horizon_s = horizon_ns / NS_PER_SECOND
    expected = rate_per_sec * horizon_s
    batch = max(64, int(expected * 1.25) + 32)
    chunks: list[np.ndarray] = []
    t_s = 0.0

    while t_s < horizon_s:
        deltas = rng.exponential(scale=1.0 / rate_per_sec, size=batch)
        cum = t_s + np.cumsum(deltas)
        valid = cum[cum < horizon_s]
        if valid.size > 0:
            chunks.append(valid)
        if cum[-1] >= horizon_s:
            break
        t_s = float(cum[-1])

    if not chunks:
        return np.empty(0, dtype=np.int64)
    times_ns = np.rint(np.concatenate(chunks) * NS_PER_SECOND).astype(np.int64)
    times_ns = np.clip(times_ns, 0, horizon_ns - 1)
    # Enforce strict monotonicity after rounding to integer ns
    for i in range(1, times_ns.shape[0]):
        if times_ns[i] <= times_ns[i - 1]:
            times_ns[i] = times_ns[i - 1] + 1
    return times_ns[times_ns < horizon_ns]


class HawkesProcess:
    """Univariate exponential-kernel Hawkes process simulated via Ogata thinning.

    Intensity: `lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta * (t - t_i))`.
    Theoretical stationary mean intensity: `mu / (1 - alpha / beta)`.
    """

    def __init__(self, *, mu: float, alpha: float, beta: float) -> None:
        if mu < 0.0 or not math.isfinite(mu):
            raise ValueError(f"mu must be >= 0, got {mu}")
        if alpha < 0.0 or beta <= 0.0:
            raise ValueError(f"alpha must be >= 0 and beta > 0, got {(alpha, beta)}")
        if alpha >= beta:
            raise ValueError(f"Stationarity requires alpha < beta, got {alpha} >= {beta}")
        self.mu = float(mu)
        self.alpha = float(alpha)
        self.beta = float(beta)

    @property
    def branching_ratio(self) -> float:
        """Return expected offspring per event (`alpha / beta < 1`)."""
        return self.alpha / self.beta

    @property
    def theoretical_mean_rate(self) -> float:
        """Return stationary asymptotic event rate `mu / (1 - alpha / beta)`."""
        return self.mu / (1.0 - self.branching_ratio)

    @property
    def theoretical_fano_factor(self) -> float:
        """Return asymptotic count variance-to-mean ratio `1 / (1 - alpha / beta)^2`."""
        denom = 1.0 - self.branching_ratio
        return 1.0 / (denom * denom)

    def simulate_ns(self, horizon_ns: int, rng: np.random.Generator) -> np.ndarray:
        """Simulate Hawkes arrival timestamps in nanoseconds over `[0, horizon_ns)`."""
        if horizon_ns <= 0 or self.mu == 0.0:
            return np.empty(0, dtype=np.int64)
        horizon_s = horizon_ns / NS_PER_SECOND
        arrivals_s: list[float] = []
        t = 0.0
        r_state = 0.0  # sum_{t_i < t} exp(-beta * (t - t_i))

        while t < horizon_s:
            lam_bar = self.mu + self.alpha * r_state
            if lam_bar <= 0.0:
                break
            dt = float(rng.exponential(1.0 / lam_bar))
            t_cand = t + dt
            if t_cand >= horizon_s:
                break
            r_decayed = r_state * math.exp(-self.beta * dt)
            lam_cand = self.mu + self.alpha * r_decayed
            if float(rng.uniform(0.0, 1.0)) * lam_bar <= lam_cand:
                arrivals_s.append(t_cand)
                r_state = r_decayed + 1.0
            else:
                r_state = r_decayed
            t = t_cand

        if not arrivals_s:
            return np.empty(0, dtype=np.int64)
        times_ns = np.rint(np.asarray(arrivals_s, dtype=np.float64) * NS_PER_SECOND).astype(
            np.int64
        )
        times_ns = np.clip(times_ns, 0, horizon_ns - 1)
        for i in range(1, times_ns.shape[0]):
            if times_ns[i] <= times_ns[i - 1]:
                times_ns[i] = times_ns[i - 1] + 1
        return times_ns[times_ns < horizon_ns]
