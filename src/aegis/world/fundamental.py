"""Latent fundamental price process: jump-diffusion with Markov regime switching.

Units & Invariants:
    - `base_volatility` is specified as fractional daily volatility over a `23,400 s`
      trading session (`sigma_sec = base_volatility / sqrt(23400)`).
    - Fundamental value `V_t` is strictly positive (`V_t = V_0 * exp(X_t)`).
    - The entire exogenous path depends solely on `(scenario, rng)` — zero feedback
      from agent orders and zero look-ahead inside strategy modules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from aegis.core.config import ScenarioConfig

SECONDS_PER_SESSION = 23_400.0
NS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class FundamentalPath:
    """Pre-simulated exogenous fundamental trajectory on a uniform `step_ns` grid."""

    step_ns: int
    times_ns: np.ndarray
    values: np.ndarray
    regimes: np.ndarray  # 0 = calm, 1 = volatile
    jump_sizes_ticks: np.ndarray

    def index_at(self, ts_ns: int) -> int:
        """Return clamped grid index for timestamp `ts_ns`."""
        if ts_ns <= 0:
            return 0
        idx = ts_ns // self.step_ns
        max_idx = int(self.values.shape[0]) - 1
        return min(idx, max_idx)

    def value_at(self, ts_ns: int) -> float:
        """Return fundamental price `V_t` at `ts_ns`."""
        return float(self.values[self.index_at(ts_ns)])

    def regime_at(self, ts_ns: int) -> int:
        """Return Markov regime (`0`=calm, `1`=volatile) at `ts_ns`."""
        return int(self.regimes[self.index_at(ts_ns)])

    def oracle_future_value(self, ts_ns: int, lead_ns: int) -> float:
        """Return `V_{ts_ns + lead_ns}` strictly for authorized informed adversaries."""
        return self.value_at(ts_ns + max(0, lead_ns))

    def recent_jump_ticks(self, ts_ns: int, lookback_ns: int) -> float:
        """Return cumulative jump magnitude (in ticks) over `(ts_ns - lookback_ns, ts_ns]`."""
        end_idx = self.index_at(ts_ns)
        start_idx = self.index_at(max(0, ts_ns - max(0, lookback_ns)))
        if end_idx <= start_idx:
            return float(self.jump_sizes_ticks[end_idx])
        return float(np.sum(self.jump_sizes_ticks[start_idx + 1 : end_idx + 1]))


def simulate_fundamental(
    scenario: ScenarioConfig,
    rng: np.random.Generator,
    *,
    horizon_ns: int | None = None,
    step_ms: int = 10,
) -> FundamentalPath:
    """Simulate latent jump-diffusion `V_t` with 2-state Markov volatility switching."""
    if step_ms < 1:
        raise ValueError(f"step_ms must be >= 1, got {step_ms}")
    total_ns = horizon_ns if horizon_ns is not None else scenario.episode_seconds * NS_PER_SECOND
    step_ns = step_ms * 1_000_000
    n_steps = max(1, (total_ns + step_ns - 1) // step_ns)
    dt_s = step_ms / 1_000.0

    sigma_calm_sec = scenario.base_volatility / math.sqrt(SECONDS_PER_SESSION)
    sigma_vol_sec = sigma_calm_sec * scenario.volatile_vol_mult
    jump_sigma_log = (scenario.jump_std_ticks * scenario.tick_size) / scenario.initial_price

    times_ns = np.arange(n_steps + 1, dtype=np.int64) * step_ns
    values = np.empty(n_steps + 1, dtype=np.float64)
    regimes = np.zeros(n_steps + 1, dtype=np.int8)
    jump_ticks = np.zeros(n_steps + 1, dtype=np.float64)
    values[0] = scenario.initial_price

    p_switch = min(0.5, scenario.regime_switch_rate * dt_s) if scenario.regime_switching else 0.0
    p_switch_back = (
        min(0.5, 2.0 * scenario.regime_switch_rate * dt_s) if scenario.regime_switching else 0.0
    )

    z_diff = rng.normal(0.0, 1.0, size=n_steps)
    u_switch = rng.uniform(0.0, 1.0, size=n_steps)
    jump_counts = (
        rng.poisson(scenario.jump_intensity * dt_s, size=n_steps)
        if scenario.jump_intensity > 0.0
        else np.zeros(n_steps, dtype=np.int64)
    )
    jump_normals = rng.normal(0.0, 1.0, size=n_steps)

    log_price = math.log(scenario.initial_price)
    regime = 0
    sqrt_dt = math.sqrt(dt_s)

    for i in range(n_steps):
        if scenario.regime_switching:
            thresh = p_switch if regime == 0 else p_switch_back
            if u_switch[i] < thresh:
                regime = 1 - regime
        regimes[i + 1] = regime

        sigma = sigma_calm_sec if regime == 0 else sigma_vol_sec
        diff_inc = -0.5 * sigma * sigma * dt_s + sigma * sqrt_dt * float(z_diff[i])

        j_count = int(jump_counts[i])
        if j_count > 0 and jump_sigma_log > 0.0:
            # Sum of j_count iid Normal(0, jump_sigma_log) has std sqrt(j_count) * jump_sigma_log
            jump_log = math.sqrt(j_count) * jump_sigma_log * float(jump_normals[i])
            jump_ticks[i + 1] = (
                math.exp(log_price + jump_log) - math.exp(log_price)
            ) / scenario.tick_size
        else:
            jump_log = 0.0

        log_price += diff_inc + jump_log
        values[i + 1] = math.exp(log_price)

    return FundamentalPath(
        step_ns=step_ns,
        times_ns=times_ns,
        values=values,
        regimes=regimes,
        jump_sizes_ticks=jump_ticks,
    )
