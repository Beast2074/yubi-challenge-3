"""Contextual Thompson sampling with NIG posteriors, CUSUM reset & fill-rate PI controller.

Invariants:
    - All arm updates, CUSUM change-point resets, and posterior draws occur strictly at
      simulated window boundaries (`ts_sim_ns >= next_window_ns`), eliminating intra-window
      chatter.
    - All randomness draws strictly from an injected seeded `np.random.Generator`.
    - Slow fill-rate PI controller + uptime floor act upstream of `RiskGovernor`, which runs
      last and can never be bypassed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class BanditArm:
    """Discrete adaptive control preset `(gamma_mult, toxicity_aggr)`."""

    arm_id: int
    gamma_mult: float
    toxicity_aggr: float


DEFAULT_ARMS: tuple[BanditArm, ...] = (
    BanditArm(arm_id=0, gamma_mult=0.5, toxicity_aggr=0.7),
    BanditArm(arm_id=1, gamma_mult=0.75, toxicity_aggr=0.9),
    BanditArm(arm_id=2, gamma_mult=1.0, toxicity_aggr=1.0),
    BanditArm(arm_id=3, gamma_mult=1.75, toxicity_aggr=1.25),
    BanditArm(arm_id=4, gamma_mult=3.0, toxicity_aggr=1.6),
)

REGIMES: tuple[str, ...] = ("CALM", "NORMAL", "STRESSED")


def classify_regime(
    *,
    vol_ratio: float,
    p_tox_max: float,
    spread_z: float,
) -> str:
    """Classify discrete causal regime from current microstructure state."""
    if vol_ratio >= 1.75 or p_tox_max >= 0.52 or spread_z >= 2.0:
        return "STRESSED"
    if vol_ratio <= 0.85 and p_tox_max <= 0.25 and spread_z <= 0.5:
        return "CALM"
    return "NORMAL"


@dataclass(slots=True)
class NIGPosterior:
    """Discounted Normal-Inverse-Gamma conjugate posterior parameters."""

    mu: float = 0.0
    kappa: float = 2.5
    alpha: float = 4.0
    beta: float = 0.8

    def sample(self, rng: np.random.Generator) -> float:
        """Draw one Thompson sample `theta ~ Normal(mu, sigma^2 / kappa)`."""
        tau = float(rng.gamma(shape=max(1e-3, self.alpha), scale=1.0 / max(1e-6, self.beta)))
        var = 1.0 / max(1e-9, tau * max(1e-6, self.kappa))
        return float(self.mu + math.sqrt(var) * float(rng.normal()))

    def update(self, reward: float, *, discount: float) -> None:
        """Apply discounted Bayesian conjugate update for one closed-window reward."""
        d_k = max(1e-4, discount * self.kappa)
        new_k = d_k + 1.0
        diff = reward - self.mu
        new_mu = (d_k * self.mu + reward) / new_k
        new_alpha = max(1.0, discount * self.alpha + 0.5)
        new_beta = max(1e-4, discount * self.beta + 0.5 * (d_k / new_k) * (diff * diff))
        self.mu = new_mu
        self.kappa = new_k
        self.alpha = new_alpha
        self.beta = new_beta

    def soften_for_reset(self, retain_factor: float = 0.25) -> None:
        """Shrink posterior certainty toward diffuse prior upon CUSUM change-point."""
        self.kappa = max(0.5, retain_factor * self.kappa)
        self.alpha = max(1.5, retain_factor * self.alpha)
        self.beta = max(0.8, retain_factor * self.beta)


@dataclass(frozen=True, slots=True)
class AdaptationDecision:
    """Active window control outputs consumed by `AegisPolicy` upstream of RiskGovernor."""

    arm: BanditArm
    regime: str
    spread_mult: float
    enforce_uptime_floor: bool
    rolling_uptime: float
    fill_rate_per_min: float
    cusum_resets: int
    window_updates: int


class ContextualThompsonBandit:
    """Windowed contextual Thompson sampler over `(gamma_mult, toxicity_aggr)` with CUSUM."""

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        arms: tuple[BanditArm, ...] = DEFAULT_ARMS,
        window_sim_seconds: int = 30,
        discount: float = 0.90,
        cusum_slack: float = 0.5,
        cusum_threshold: float = 3.0,
        initial_arm_idx: int = 2,
    ) -> None:
        self._rng = rng
        self.arms = arms
        self.window_ns = max(1, int(window_sim_seconds)) * 1_000_000_000
        self.discount = float(discount)
        self.cusum_slack = float(cusum_slack)
        self.cusum_threshold = float(cusum_threshold)

        self._posteriors: dict[str, list[NIGPosterior]] = {
            reg: [NIGPosterior(mu=0.15 if a.arm_id == initial_arm_idx else 0.0) for a in arms]
            for reg in REGIMES
        }
        self._cusum_pos: float = 0.0
        self._cusum_neg: float = 0.0
        self._mo_baseline: float = 0.0

        self.current_arm: BanditArm = arms[min(initial_arm_idx, len(arms) - 1)]
        self.current_regime: str = "NORMAL"
        self.next_window_ns: int = self.window_ns
        self.window_updates: int = 0
        self.cusum_resets: int = 0
        self.arm_selection_counts: dict[int, int] = {a.arm_id: 0 for a in arms}
        self.arm_selection_counts[self.current_arm.arm_id] += 1

    def on_window_boundary(
        self,
        *,
        ts_sim_ns: int,
        reward: float,
        window_mean_markout_ticks: float,
        new_regime: str,
    ) -> bool:
        """If `ts_sim_ns >= next_window_ns`, update posterior, check CUSUM, and select new arm.

        Returns True iff a boundary transition fired.
        """
        if ts_sim_ns < self.next_window_ns:
            return False

        clipped_r = max(-5.0, min(5.0, float(reward)))
        self._posteriors[self.current_regime][self.current_arm.arm_id].update(
            clipped_r, discount=self.discount
        )
        self.window_updates += 1

        # Two-sided CUSUM strictly on closed-window markout drift after first-window anchor
        if self.window_updates == 1:
            self._mo_baseline = float(window_mean_markout_ticks)
        else:
            dev_scale = max(1.0, abs(self._mo_baseline) + 1.0)
            dev = (float(window_mean_markout_ticks) - self._mo_baseline) / dev_scale
            self._cusum_pos = max(0.0, self._cusum_pos + dev - self.cusum_slack)
            self._cusum_neg = max(0.0, self._cusum_neg - dev - self.cusum_slack)
            self._mo_baseline = 0.85 * self._mo_baseline + 0.15 * float(window_mean_markout_ticks)

            if max(self._cusum_pos, self._cusum_neg) >= self.cusum_threshold:
                self._cusum_pos = 0.0
                self._cusum_neg = 0.0
                self.cusum_resets += 1
                for reg_arms in self._posteriors.values():
                    for post in reg_arms:
                        post.soften_for_reset(0.25)

        self.current_regime = new_regime if new_regime in self._posteriors else "NORMAL"
        draws = [p.sample(self._rng) for p in self._posteriors[self.current_regime]]
        best_idx = int(np.argmax(draws))
        self.current_arm = self.arms[best_idx]
        self.arm_selection_counts[self.current_arm.arm_id] += 1
        while self.next_window_ns <= ts_sim_ns:
            self.next_window_ns += self.window_ns
        return True


class FillRatePIController:
    """Slow causal PI controller keeping fill rate inside target band & guarding uptime floor."""

    def __init__(
        self,
        *,
        band_per_min: tuple[float, float] = (2.0, 20.0),
        kp: float = 0.08,
        ki: float = 0.03,
        min_mult: float = 0.75,
        max_mult: float = 1.85,
        uptime_floor: float = 0.70,
    ) -> None:
        self.lo_rate = float(band_per_min[0])
        self.hi_rate = float(band_per_min[1])
        self.kp = float(kp)
        self.ki = float(ki)
        self.min_mult = float(min_mult)
        self.max_mult = float(max_mult)
        self.uptime_floor = float(uptime_floor)

        self._integral: float = 0.0
        self.spread_mult: float = 1.0
        self.last_fill_rate_per_min: float = 0.5 * (self.lo_rate + self.hi_rate)
        self._steps_total: int = 0
        self._steps_quoting: int = 0

    def record_step_uptime(self, *, quoting_active: bool) -> None:
        """Accumulate quoting uptime ratio cleanly across simulation steps."""
        self._steps_total += 1
        if quoting_active:
            self._steps_quoting += 1

    @property
    def rolling_uptime(self) -> float:
        """Fraction of steps with at least one active quote (`1.0` initially)."""
        if self._steps_total == 0:
            return 1.0
        return self._steps_quoting / self._steps_total

    def update_window(self, *, fills_in_window: int, window_seconds: float) -> float:
        """Update PI spread multiplier once per window from realized fills per minute."""
        rate = (60.0 * float(fills_in_window)) / max(1.0, float(window_seconds))
        self.last_fill_rate_per_min = rate

        if rate < self.lo_rate:
            err = -(self.lo_rate - rate) / max(1.0, self.lo_rate)
        elif rate > self.hi_rate:
            err = (rate - self.hi_rate) / max(1.0, self.hi_rate)
        else:
            # Deadzone gently relaxes integral back toward nominal 1.0x
            err = 0.0
            self._integral *= 0.85

        self._integral = max(-2.5, min(2.5, self._integral + err))
        raw_mult = 1.0 + self.kp * err + self.ki * self._integral
        self.spread_mult = max(self.min_mult, min(self.max_mult, raw_mult))
        return self.spread_mult

    def enforce_uptime_floor(self) -> bool:
        """Return True when fill rate < floor or uptime below floor, blocking pull-starvation."""
        if self._steps_total < 20:
            return False
        return self.rolling_uptime < self.uptime_floor or self.last_fill_rate_per_min < self.lo_rate


class AdaptiveController:
    """Composes `ContextualThompsonBandit` and `FillRatePIController` on simulation clock."""

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        window_sim_seconds: int = 30,
        fill_rate_band_per_min: tuple[float, float] = (2.0, 20.0),
        enable_bandit: bool = True,
        enable_pi: bool = True,
    ) -> None:
        self.enable_bandit = enable_bandit
        self.enable_pi = enable_pi
        self.window_s = float(max(1, window_sim_seconds))
        self.bandit = ContextualThompsonBandit(rng, window_sim_seconds=window_sim_seconds)
        self.pi = FillRatePIController(band_per_min=fill_rate_band_per_min)

        self._window_initialized: bool = False
        self._win_start_equity: float = 0.0
        self._win_fills: int = 0
        self._win_mo_ticks_sum: float = 0.0
        self._win_mo_cnt: int = 0
        self._win_abs_inv_sum: float = 0.0
        self._win_steps: int = 0

    def observe_fill_for_window(self) -> None:
        """Increment realized fills count for the active window."""
        self._win_fills += 1

    def record_matured_markout_ticks(self, mo_ticks: float) -> None:
        """Record matured fill markout in ticks for window CUSUM tracking."""
        if math.isfinite(mo_ticks):
            self._win_mo_ticks_sum += mo_ticks
            self._win_mo_cnt += 1

    def step(
        self,
        *,
        ts_sim_ns: int,
        equity: float,
        inventory: int,
        sigma_hat: float,
        tick_size: float,
        vol_ratio: float,
        p_tox_max: float,
        spread_z: float,
        quoting_active: bool,
    ) -> AdaptationDecision:
        """Step window accumulators cleanly and return current adaptive control multipliers."""
        if not self._window_initialized:
            self._win_start_equity = equity
            self._window_initialized = True

        self.pi.record_step_uptime(quoting_active=quoting_active)
        self._win_abs_inv_sum += abs(float(inventory))
        self._win_steps += 1

        if ts_sim_ns >= self.bandit.next_window_ns:
            dpnl = equity - self._win_start_equity
            mean_inv = self._win_abs_inv_sum / max(1, self._win_steps)
            vol_scale = max(tick_size * 10.0, sigma_hat * math.sqrt(self.window_s) * 20.0)
            reward = (dpnl - 0.02 * sigma_hat * mean_inv) / vol_scale
            mean_mo_ticks = (
                self._win_mo_ticks_sum / self._win_mo_cnt if self._win_mo_cnt > 0 else 0.0
            )
            new_reg = classify_regime(vol_ratio=vol_ratio, p_tox_max=p_tox_max, spread_z=spread_z)
            if self.enable_bandit:
                self.bandit.on_window_boundary(
                    ts_sim_ns=ts_sim_ns,
                    reward=reward,
                    window_mean_markout_ticks=mean_mo_ticks,
                    new_regime=new_reg,
                )
            else:
                while self.bandit.next_window_ns <= ts_sim_ns:
                    self.bandit.next_window_ns += self.bandit.window_ns
            if self.enable_pi:
                self.pi.update_window(fills_in_window=self._win_fills, window_seconds=self.window_s)
            self._win_start_equity = equity
            self._win_fills = 0
            self._win_mo_ticks_sum = 0.0
            self._win_mo_cnt = 0
            self._win_abs_inv_sum = 0.0
            self._win_steps = 0

        arm = self.bandit.current_arm if self.enable_bandit else DEFAULT_ARMS[2]
        spread_mult = self.pi.spread_mult if self.enable_pi else 1.0
        uptime_floor_active = self.pi.enforce_uptime_floor() if self.enable_pi else False
        return AdaptationDecision(
            arm=arm,
            regime=self.bandit.current_regime,
            spread_mult=spread_mult,
            enforce_uptime_floor=uptime_floor_active,
            rolling_uptime=self.pi.rolling_uptime,
            fill_rate_per_min=self.pi.last_fill_rate_per_min,
            cusum_resets=self.bandit.cusum_resets,
            window_updates=self.bandit.window_updates,
        )
