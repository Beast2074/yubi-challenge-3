"""Typed Pydantic v2 configuration models and `--set` live override loader.

Invariants:
    - Unknown keys are rejected (`extra="forbid"`).
    - Config instances are immutable (`frozen=True`).
    - Train, validation, and test seed ranges are strictly pairwise disjoint.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aegis.core.hashing import hash_object


class ScenarioConfig(BaseModel):
    """Market simulator scenario parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    tick_size: float = Field(gt=0.0)
    lot_size: int = Field(ge=1)
    initial_price: float = Field(gt=0.0)
    episode_seconds: int = Field(ge=1)
    our_latency_us_median: float = Field(gt=0.0)
    our_latency_sigma: float = Field(ge=0.0)
    rival_latency_us_median_range: tuple[float, float]
    maker_rebate_per_share: float = Field(ge=0.0)
    taker_fee_per_share: float = Field(ge=0.0)
    starting_capital: float = Field(gt=0.0)
    base_volatility: float = Field(gt=0.0)
    jump_intensity: float = Field(ge=0.0)
    noise_arrival_rate: float = Field(gt=0.0)
    informed_share: float = Field(ge=0.0, le=1.0)
    use_hawkes_flow: bool = False
    hawkes_alpha: float = Field(default=4.0, ge=0.0)
    hawkes_beta: float = Field(default=10.0, gt=0.0)
    jump_std_ticks: float = Field(default=3.0, ge=0.0)
    regime_switching: bool = False
    volatile_vol_mult: float = Field(default=2.5, ge=1.0)
    regime_switch_rate: float = Field(default=0.02, ge=0.0)
    momentum_ignition_rate: float = Field(default=0.0, ge=0.0)
    quote_stuffer_rate: float = Field(default=0.0, ge=0.0)
    sweeper_rate: float = Field(default=0.0, ge=0.0)
    latency_arb_enabled: bool = False
    camouflage_enabled: bool = False
    informed_lead_ms: float = Field(default=50.0, ge=0.0)
    rival_mm_count: int = Field(default=2, ge=0)

    @model_validator(mode="after")
    def _validate_rival_latency_range(self) -> ScenarioConfig:
        lo, hi = self.rival_latency_us_median_range
        if lo <= 0.0 or hi < lo:
            raise ValueError(
                f"rival_latency_us_median_range must satisfy 0 < lo <= hi, got {(lo, hi)}"
            )
        if self.use_hawkes_flow and self.hawkes_alpha >= self.hawkes_beta:
            msg = (
                f"Hawkes stability requires alpha < beta, got "
                f"{self.hawkes_alpha} >= {self.hawkes_beta}"
            )
            raise ValueError(msg)
        return self


class RiskConfig(BaseModel):
    """Hard risk-governor and kill-switch limits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    q_max: int = Field(ge=1)
    drawdown_soft_pct: float = Field(gt=0.0)
    drawdown_hard_pct: float = Field(gt=0.0)
    max_orders_per_second: int = Field(ge=1)
    max_cancel_to_fill_ratio: float = Field(gt=0.0)
    price_collar_ticks: int = Field(ge=1)
    stale_data_ms: int = Field(ge=1)
    min_quote_dwell_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_drawdowns(self) -> RiskConfig:
        if self.drawdown_hard_pct <= self.drawdown_soft_pct:
            raise ValueError(
                "drawdown_hard_pct must exceed drawdown_soft_pct "
                f"({self.drawdown_hard_pct} <= {self.drawdown_soft_pct})"
            )
        return self


class AgentConfig(BaseModel):
    """Strategy, toxicity, and adaptation hyperparameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gamma_prior_grid: tuple[float, ...] = Field(min_length=1)
    bandit_window_sim_seconds: int = Field(ge=1)
    toxicity_theta_ticks: float = Field(ge=0.0)
    toxicity_horizon_ms: int = Field(ge=1)
    theta_pull: float = Field(gt=0.0, le=1.0)
    theta_resume: float = Field(ge=0.0, lt=1.0)
    toxicity_min_dwell_s: float = Field(ge=0.0)
    size_scaling_beta: float = Field(ge=0.0)
    ewma_vol_halflife_events: int = Field(ge=1)
    fill_rate_band_per_min: tuple[float, float]

    @model_validator(mode="after")
    def _validate_thresholds(self) -> AgentConfig:
        if any(g <= 0.0 for g in self.gamma_prior_grid):
            raise ValueError("All gamma_prior_grid entries must be > 0")
        if self.theta_resume >= self.theta_pull:
            raise ValueError(
                f"theta_resume ({self.theta_resume}) must be < theta_pull ({self.theta_pull})"
            )
        lo, hi = self.fill_rate_band_per_min
        if lo < 0.0 or hi <= lo:
            raise ValueError(f"fill_rate_band_per_min must satisfy 0 <= lo < hi, got {(lo, hi)}")
        return self


class SeedRange(BaseModel):
    """Closed integer seed interval `[start, end]`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequence(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return {"start": value[0], "end": value[1]}
        return value

    @model_validator(mode="after")
    def _validate_order(self) -> SeedRange:
        if self.end < self.start:
            raise ValueError(f"SeedRange end ({self.end}) < start ({self.start})")
        return self

    def contains(self, seed: int) -> bool:
        """Return True iff `seed` falls within `[start, end]`."""
        return self.start <= seed <= self.end

    def overlaps(self, other: SeedRange) -> bool:
        """Return True iff this closed range shares at least one seed with `other`."""
        return not (self.end < other.start or other.end < self.start)


class EvalConfig(BaseModel):
    """Evaluation and train/validation/test seed-split configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seeds_train: SeedRange
    seeds_val: SeedRange
    seeds_test: SeedRange
    bootstrap_resamples: int = Field(ge=100)
    quick_seeds: int = Field(ge=1)
    quick_scenarios: int = Field(ge=1)
    quick_episode_seconds: int = Field(ge=1)
    full_seeds: int = Field(ge=1)
    full_scenarios: int = Field(ge=1)
    full_episode_seconds: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_disjoint_splits(self) -> EvalConfig:
        pairs = (
            ("seeds_train", self.seeds_train, "seeds_val", self.seeds_val),
            ("seeds_train", self.seeds_train, "seeds_test", self.seeds_test),
            ("seeds_val", self.seeds_val, "seeds_test", self.seeds_test),
        )
        for name_a, range_a, name_b, range_b in pairs:
            if range_a.overlaps(range_b):
                raise ValueError(
                    f"Seed ranges {name_a} {range_a} and {name_b} {range_b} must be disjoint"
                )
        return self


class AegisConfig(BaseModel):
    """Top-level validated configuration for a simulation or evaluation run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_name: str = Field(min_length=1)
    master_seed: int = Field(ge=0)
    scenario: ScenarioConfig
    risk: RiskConfig
    agent: AgentConfig
    eval: EvalConfig


def _parse_override(expr: str) -> tuple[list[str], Any]:
    """Parse one `dotted.key.path=yaml_value` override expression."""
    if "=" not in expr:
        raise ValueError(f"Override must have form 'key.path=value', got {expr!r}")
    key_path, raw_value = expr.split("=", 1)
    parts = key_path.split(".")
    if not key_path or any(not p for p in parts):
        raise ValueError(f"Invalid override key path in {expr!r}")
    parsed_value = yaml.safe_load(raw_value)
    return parts, parsed_value


def apply_overrides(raw: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Return a deep copy of `raw` with dotted `--set key.path=value` overrides applied."""
    updated: dict[str, Any] = copy.deepcopy(raw)
    for expr in overrides:
        parts, value = _parse_override(expr)
        cursor: dict[str, Any] = updated
        for key in parts[:-1]:
            nxt = cursor.get(key)
            if not isinstance(nxt, dict):
                raise ValueError(f"Override path segment {key!r} is not a mapping in {expr!r}")
            cursor = nxt
        cursor[parts[-1]] = value
    return updated


def load_config(
    path: Path,
    overrides: Sequence[str] | None = None,
) -> tuple[AegisConfig, str]:
    """Load, override, validate, and hash an `AegisConfig` YAML file."""
    raw_loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_loaded, dict):
        raise ValueError(f"Config file {path} must deserialize to a mapping")
    merged = apply_overrides(raw_loaded, overrides or ())
    config = AegisConfig.model_validate(merged)
    return config, hash_object(config)
