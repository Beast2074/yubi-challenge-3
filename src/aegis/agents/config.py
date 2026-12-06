"""Validated Pydantic YAML loaders for adversary and baseline agent rosters."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from aegis.agents.baselines import FixedASMMConfig, PennyJumperConfig, SymmetricMMConfig
from aegis.agents.informed import InformedTraderConfig, ToxicityCamouflageConfig
from aegis.agents.latency_arb import LatencyArbConfig
from aegis.agents.momentum_ignition import MomentumIgnitionConfig
from aegis.agents.noise import NoiseTraderConfig
from aegis.agents.quote_stuffer import QuoteStufferConfig
from aegis.agents.sweeper import SweeperConfig

CONFIGS_AGENTS_DIR = Path(__file__).resolve().parents[3] / "configs" / "agents"


class AdversaryProbeConfig(BaseModel):
    """Validated parameters for paired adversary markout evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    episode_seconds: int = Field(ge=1)
    train_seed_start: int = Field(ge=0)
    train_seed_count: int = Field(ge=1)
    bootstrap_resamples: int = Field(ge=100)
    mm_half_spread_ticks: int = Field(ge=1)
    mm_quote_lots: int = Field(ge=1)
    mm_q_max: int = Field(ge=1)
    noise_arrival_rate: float = Field(gt=0.0)
    probe_noise_passive_prob: float = Field(ge=0.0, le=1.0)
    probe_noise_min_depth_ticks: int = Field(ge=1)
    probe_noise_max_depth_ticks: int = Field(ge=1)
    probe_noise_max_lots: int = Field(ge=1)
    probe_noise_cancel_ns: int = Field(ge=0)
    probe_noise_max_resting: int = Field(ge=1)
    base_volatility_default: float = Field(gt=0.0)
    jump_intensity_default: float = Field(ge=0.0)
    base_volatility_calm: float = Field(gt=0.0)
    jump_intensity_calm: float = Field(ge=0.0)
    base_volatility_arb: float = Field(gt=0.0)
    jump_intensity_arb: float = Field(ge=0.0)


class AdversariesRosterConfig(BaseModel):
    """Complete validated adversary configuration bundle loaded from YAML."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    noise: NoiseTraderConfig
    informed: InformedTraderConfig
    camouflage: ToxicityCamouflageConfig
    momentum_ignition: MomentumIgnitionConfig
    quote_stuffer: QuoteStufferConfig
    sweeper: SweeperConfig
    latency_arb: LatencyArbConfig
    probe: AdversaryProbeConfig


class BaselinesRosterConfig(BaseModel):
    """Complete validated baseline/rival market-maker bundle loaded from YAML."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symmetric_mm: SymmetricMMConfig
    fixed_as_mm: FixedASMMConfig
    penny_jumper: PennyJumperConfig


@lru_cache(maxsize=4)
def _load_cached_adversaries(target: Path) -> AdversariesRosterConfig:
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    return AdversariesRosterConfig.model_validate(raw)


@lru_cache(maxsize=4)
def _load_cached_baselines(target: Path) -> BaselinesRosterConfig:
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    return BaselinesRosterConfig.model_validate(raw)


def load_adversaries_config(path: Path | None = None) -> AdversariesRosterConfig:
    """Load and validate adversary parameters from YAML."""
    target = path if path is not None else CONFIGS_AGENTS_DIR / "adversaries.yaml"
    return _load_cached_adversaries(target.resolve())


def load_baselines_config(path: Path | None = None) -> BaselinesRosterConfig:
    """Load and validate baseline/rival agent parameters from YAML."""
    target = path if path is not None else CONFIGS_AGENTS_DIR / "baselines.yaml"
    return _load_cached_baselines(target.resolve())
