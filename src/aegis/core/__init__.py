"""Core primitives: types, deterministic clock, seeded RNG, hashing, and config."""

from aegis.core.clock import Clock, SimClock, WallClock
from aegis.core.config import (
    AegisConfig,
    AgentConfig,
    EvalConfig,
    RiskConfig,
    ScenarioConfig,
    SeedRange,
    apply_overrides,
    load_config,
)
from aegis.core.hashing import canonical_json_bytes, chain_hash, hash_object, sha256_hex
from aegis.core.rng import RngStreams
from aegis.core.types import (
    BookLevel,
    BookSnapshot,
    EventKind,
    Fill,
    KillSwitchState,
    MarketEvent,
    Order,
    OrderType,
    Quote,
    Side,
)

__all__ = [
    "AegisConfig",
    "AgentConfig",
    "BookLevel",
    "BookSnapshot",
    "Clock",
    "EvalConfig",
    "EventKind",
    "Fill",
    "KillSwitchState",
    "MarketEvent",
    "Order",
    "OrderType",
    "Quote",
    "RiskConfig",
    "RngStreams",
    "ScenarioConfig",
    "SeedRange",
    "Side",
    "SimClock",
    "WallClock",
    "apply_overrides",
    "canonical_json_bytes",
    "chain_hash",
    "hash_object",
    "load_config",
    "sha256_hex",
]
