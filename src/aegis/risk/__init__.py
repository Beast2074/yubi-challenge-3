"""Pure-function risk governor, exposure limits, and kill-switch FSM."""

from aegis.risk.governor import (
    ApprovedOrderSpec,
    GovernorDecision,
    GovernorState,
    evaluate_risk,
    initial_governor_state,
)
from aegis.risk.killswitch import KillSwitchSnapshot, initial_kill_switch, step_kill_switch
from aegis.risk.limits import (
    ExposureSnapshot,
    TokenBucketState,
    cancel_ratio_exceeded,
    clamp_order_qty_to_qmax,
    consume_rate_tokens,
    is_within_price_collar,
)

__all__ = [
    "ApprovedOrderSpec",
    "ExposureSnapshot",
    "GovernorDecision",
    "GovernorState",
    "KillSwitchSnapshot",
    "TokenBucketState",
    "cancel_ratio_exceeded",
    "clamp_order_qty_to_qmax",
    "consume_rate_tokens",
    "evaluate_risk",
    "initial_governor_state",
    "initial_kill_switch",
    "is_within_price_collar",
    "step_kill_switch",
]
