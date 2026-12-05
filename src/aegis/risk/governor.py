"""Pure-function RiskGovernor running last after strategy/bandit decisions.

Invariants (`INV-01`, `INV-02`, `INV-06`, `INV-07`):
    - No strategy or bandit module can bypass or override Governor clamping/blocks.
    - Runs strictly causally on `(ts_sim_ns, target, exposure, kill_switch, rate_state)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from aegis.core.config import RiskConfig
from aegis.core.types import KillSwitchState, OrderType, Quote, Side
from aegis.risk.killswitch import KillSwitchSnapshot, initial_kill_switch, step_kill_switch
from aegis.risk.limits import (
    ExposureSnapshot,
    TokenBucketState,
    cancel_ratio_exceeded,
    clamp_order_qty_to_qmax,
    consume_rate_tokens,
    is_within_price_collar,
)


@dataclass(frozen=True, slots=True)
class ApprovedOrderSpec:
    """Single order approved by RiskGovernor for OMS submission."""

    side: Side
    price: float
    qty: int
    order_type: OrderType


@dataclass(frozen=True, slots=True)
class GovernorState:
    """Complete immutable state of the pure RiskGovernor."""

    kill_switch: KillSwitchSnapshot
    rate_bucket: TokenBucketState
    last_quote_emit_ns: int


@dataclass(frozen=True, slots=True)
class GovernorDecision:
    """Risk-sanitized quoting instructions and diagnostic block reasons."""

    new_state: GovernorState
    cancel_all: bool
    approved_bid: ApprovedOrderSpec | None
    approved_ask: ApprovedOrderSpec | None
    unwind_ioc: ApprovedOrderSpec | None
    reasons: tuple[str, ...]
    keep_bid: bool = False
    keep_ask: bool = False

    @property
    def kill_switch_state(self) -> KillSwitchState:
        """Convenience accessor for current operational mode."""
        return self.new_state.kill_switch.state


def initial_governor_state(config: RiskConfig, starting_capital: float) -> GovernorState:
    """Initialize RiskGovernor state deterministically for an episode."""
    return GovernorState(
        kill_switch=initial_kill_switch(starting_capital),
        rate_bucket=TokenBucketState(
            tokens=float(config.max_orders_per_second),
            last_ts_ns=0,
            capacity=float(config.max_orders_per_second),
            rate_per_s=float(config.max_orders_per_second),
        ),
        last_quote_emit_ns=-1,
    )


def _snap_tick(price: float, tick_size: float, *, side: Side) -> float:
    if side == Side.BUY:
        ticks = max(1, math.floor(price / tick_size + 1e-12))
    else:
        ticks = max(1, math.ceil(price / tick_size - 1e-12))
    return round(ticks * tick_size, 10)


def _defensive_widen(quote: Quote, ref_price: float, tick_size: float, lot_size: int) -> Quote:
    """Widen offsets 2x around `ref_price` and halve sizes in soft-drawdown DEFENSIVE mode."""
    bid_p = quote.bid_price
    ask_p = quote.ask_price
    if bid_p is not None:
        dist = max(tick_size, ref_price - bid_p)
        bid_p = _snap_tick(max(tick_size, ref_price - 2.0 * dist), tick_size, side=Side.BUY)
    if ask_p is not None:
        dist = max(tick_size, ask_p - ref_price)
        ask_p = _snap_tick(ref_price + 2.0 * dist, tick_size, side=Side.SELL)
    if bid_p is not None and ask_p is not None and bid_p >= ask_p:
        ask_p = _snap_tick(bid_p + tick_size, tick_size, side=Side.SELL)
    bid_q = max(lot_size, (quote.bid_qty // (2 * lot_size)) * lot_size) if quote.bid_qty > 0 else 0
    ask_q = max(lot_size, (quote.ask_qty // (2 * lot_size)) * lot_size) if quote.ask_qty > 0 else 0
    return Quote(
        bid_price=bid_p, bid_qty=bid_q, ask_price=ask_p, ask_qty=ask_q, ts_sim_ns=quote.ts_sim_ns
    )


def _sanitize_side_order(
    *,
    side: Side,
    raw_price: float | None,
    raw_qty: int,
    exposure: ExposureSnapshot,
    ref_price: float,
    tick_size: float,
    lot_size: int,
    config: RiskConfig,
    reasons: list[str],
) -> ApprovedOrderSpec | None:
    if raw_price is None or raw_qty <= 0:
        return None
    if not is_within_price_collar(
        price=raw_price,
        ref_price=ref_price,
        tick_size=tick_size,
        collar_ticks=config.price_collar_ticks,
    ):
        reasons.append(f"collar_reject_{side.value.lower()}")
        return None
    clipped = clamp_order_qty_to_qmax(
        exposure=exposure,
        side=side,
        proposed_qty=raw_qty,
        q_max=config.q_max,
    )
    clipped = (clipped // lot_size) * lot_size
    if clipped <= 0:
        reasons.append(f"qmax_block_{side.value.lower()}")
        return None
    return ApprovedOrderSpec(
        side=side,
        price=_snap_tick(raw_price, tick_size, side=side),
        qty=clipped,
        order_type=OrderType.POST_ONLY,
    )


def evaluate_risk(
    state: GovernorState,
    *,
    ts_sim_ns: int,
    quote: Quote,
    exposure: ExposureSnapshot,
    ref_price: float,
    tick_size: float,
    lot_size: int,
    equity: float,
    starting_capital: float,
    last_market_data_ns: int,
    connected: bool,
    reconciliation_ok: bool,
    total_cancels: int,
    total_fills: int,
    config: RiskConfig,
    quote_changed: bool = True,
    resting_bid: tuple[float, int] | None = None,
    resting_ask: tuple[float, int] | None = None,
) -> GovernorDecision:
    """Enforce hard kill-switch, worst-case bounds, collar, dwell, and rate limits."""
    ks = step_kill_switch(
        state.kill_switch,
        ts_sim_ns=ts_sim_ns,
        equity=equity,
        starting_capital=starting_capital,
        last_market_data_ns=last_market_data_ns,
        connected=connected,
        reconciliation_ok=reconciliation_ok,
        config=config,
    )
    reasons: list[str] = []

    if ks.state == KillSwitchState.HALT:
        reasons.append(ks.halt_reason or "halt")
        unwind: ApprovedOrderSpec | None = None
        if exposure.inventory != 0 and connected and math.isfinite(ref_price) and ref_price > 0:
            unwind_side = Side.SELL if exposure.inventory > 0 else Side.BUY
            unwind_qty = min(abs(exposure.inventory), max(lot_size, config.q_max // 4))
            unwind_qty = (unwind_qty // lot_size) * lot_size
            if unwind_qty > 0:
                collar = config.price_collar_ticks * tick_size
                px = (
                    max(tick_size, ref_price - min(collar, 2.0 * tick_size))
                    if unwind_side == Side.SELL
                    else ref_price + min(collar, 2.0 * tick_size)
                )
                unwind = ApprovedOrderSpec(
                    side=unwind_side,
                    price=_snap_tick(px, tick_size, side=unwind_side),
                    qty=unwind_qty,
                    order_type=OrderType.IOC,
                )
        new_state = replace(state, kill_switch=ks)
        return GovernorDecision(
            new_state=new_state,
            cancel_all=True,
            approved_bid=None,
            approved_ask=None,
            unwind_ioc=unwind,
            reasons=tuple(reasons),
        )

    stale_ns = config.stale_data_ms * 1_000_000
    if not connected or (ts_sim_ns - last_market_data_ns) > stale_ns or not reconciliation_ok:
        reasons.append(ks.defensive_reason or "feed_unavailable")
        return GovernorDecision(
            new_state=replace(state, kill_switch=ks),
            cancel_all=True,
            approved_bid=None,
            approved_ask=None,
            unwind_ioc=None,
            reasons=tuple(reasons),
        )

    working_quote = quote
    if ks.state == KillSwitchState.DEFENSIVE:
        reasons.append(ks.defensive_reason or "defensive")
        working_quote = _defensive_widen(quote, ref_price, tick_size, lot_size)

    keep_bid = (
        resting_bid is not None
        and ks.state == KillSwitchState.NORMAL
        and working_quote.bid_price is not None
        and working_quote.bid_qty > 0
        and abs(resting_bid[0] - _snap_tick(working_quote.bid_price, tick_size, side=Side.BUY))
        < 1e-9
        and resting_bid[1] == working_quote.bid_qty
        and exposure.worst_case_long <= config.q_max
        and is_within_price_collar(
            price=resting_bid[0],
            ref_price=ref_price,
            tick_size=tick_size,
            collar_ticks=config.price_collar_ticks,
        )
    )
    keep_ask = (
        resting_ask is not None
        and ks.state == KillSwitchState.NORMAL
        and working_quote.ask_price is not None
        and working_quote.ask_qty > 0
        and abs(resting_ask[0] - _snap_tick(working_quote.ask_price, tick_size, side=Side.SELL))
        < 1e-9
        and resting_ask[1] == working_quote.ask_qty
        and exposure.worst_case_short >= -config.q_max
        and is_within_price_collar(
            price=resting_ask[0],
            ref_price=ref_price,
            tick_size=tick_size,
            collar_ticks=config.price_collar_ticks,
        )
    )

    if cancel_ratio_exceeded(
        total_cancels=total_cancels,
        total_fills=total_fills,
        max_cancel_to_fill_ratio=config.max_cancel_to_fill_ratio,
    ):
        reasons.append("cancel_to_fill_limit")
        return GovernorDecision(
            new_state=replace(state, kill_switch=ks),
            cancel_all=False,
            approved_bid=None,
            approved_ask=None,
            unwind_ioc=None,
            reasons=tuple(reasons),
            keep_bid=keep_bid,
            keep_ask=keep_ask,
        )

    need_new_side = not (keep_bid and keep_ask)
    dwell_ns = config.min_quote_dwell_ms * 1_000_000
    if (
        need_new_side
        and quote_changed
        and state.last_quote_emit_ns >= 0
        and (ts_sim_ns - state.last_quote_emit_ns) < dwell_ns
    ):
        reasons.append("min_quote_dwell")
        return GovernorDecision(
            new_state=replace(state, kill_switch=ks),
            cancel_all=False,
            approved_bid=None,
            approved_ask=None,
            unwind_ioc=None,
            reasons=tuple(reasons),
            keep_bid=keep_bid,
            keep_ask=keep_ask,
        )

    bid_spec = (
        None
        if keep_bid
        else _sanitize_side_order(
            side=Side.BUY,
            raw_price=working_quote.bid_price,
            raw_qty=working_quote.bid_qty,
            exposure=exposure,
            ref_price=ref_price,
            tick_size=tick_size,
            lot_size=lot_size,
            config=config,
            reasons=reasons,
        )
    )
    ask_spec = (
        None
        if keep_ask
        else _sanitize_side_order(
            side=Side.SELL,
            raw_price=working_quote.ask_price,
            raw_qty=working_quote.ask_qty,
            exposure=exposure,
            ref_price=ref_price,
            tick_size=tick_size,
            lot_size=lot_size,
            config=config,
            reasons=reasons,
        )
    )

    # Suppress inventory-increasing side if soft defensive drawdown & inventory >= 75% q_max
    if ks.state == KillSwitchState.DEFENSIVE:
        soft_cap = max(1, int(0.75 * config.q_max))
        if bid_spec is not None and exposure.worst_case_long >= soft_cap:
            bid_spec = None
            reasons.append("defensive_inventory_cap_buy")
        if ask_spec is not None and exposure.worst_case_short <= -soft_cap:
            ask_spec = None
            reasons.append("defensive_inventory_cap_sell")

    if bid_spec is not None and ask_spec is not None and bid_spec.price >= ask_spec.price:
        reasons.append("crossed_quote_suppressed")
        ask_spec = None

    requested = (1 if bid_spec is not None else 0) + (1 if ask_spec is not None else 0)
    bucket, allowed = consume_rate_tokens(
        state.rate_bucket, ts_sim_ns=ts_sim_ns, requested=requested
    )
    if not allowed and requested > 0:
        reasons.append("rate_limit_exceeded")
        bid_spec = None
        ask_spec = None

    emit_ns = (
        ts_sim_ns if (allowed and requested > 0 and quote_changed) else state.last_quote_emit_ns
    )
    new_state = GovernorState(kill_switch=ks, rate_bucket=bucket, last_quote_emit_ns=emit_ns)
    return GovernorDecision(
        new_state=new_state,
        cancel_all=False,
        approved_bid=bid_spec,
        approved_ask=ask_spec,
        unwind_ioc=None,
        reasons=tuple(reasons),
        keep_bid=keep_bid,
        keep_ask=keep_ask,
    )
