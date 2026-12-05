"""Pure-function strategy policy pipeline (Features -> FairValue -> Intensity -> GLFT).

Invariants:
    - `decide()` is deterministic and causal: depends solely on current `StrategyState`
      and events with `ts_sim_ns <= event.ts_sim_ns` (`INV-09`).
    - Never reads wall-clock time, global RNG, or latent fundamental prices.
    - Output quotes obey tick alignment, positive sizes, and `bid < ask` (`INV-05`).
"""

from __future__ import annotations

from dataclasses import dataclass

from aegis.core.types import BookSnapshot, Fill, Quote, Side
from aegis.strategy.fairvalue import FairValueEstimate, FairValueEstimator
from aegis.strategy.features import FeatureTracker, FeatureVector
from aegis.strategy.intensity import IntensityEstimate, IntensityEstimator
from aegis.strategy.quoting import (
    QuoteTarget,
    avellaneda_stoikov_offsets,
    glft_offsets,
    snap_and_sanitize_quotes,
)


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    """Configuration for pure `AegisPolicy` quoting pipeline."""

    mode: str = "GLFT"  # "AS" | "GLFT"
    tick_size: float = 0.01
    lot_size: int = 1
    initial_price: float = 100.0
    q_max: int = 50
    gamma: float = 0.1
    tau_s: float = 10.0
    quote_lots: int = 1
    a_prior: float = 2.0
    k_prior_per_tick: float = 0.4
    vol_halflife_events: int = 200
    collar_ticks: int = 20


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Full explainable quote construction output for decision tracing."""

    quote: Quote
    target: QuoteTarget
    fair_value: FairValueEstimate
    intensity: IntensityEstimate
    features: FeatureVector


class AegisPolicy:
    """Causal quoting pipeline composing incremental estimators and GLFT/AS kernels."""

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config
        self.features = FeatureTracker(tick_size=config.tick_size)
        self.fairvalue = FairValueEstimator(
            tick_size=config.tick_size,
            initial_price=config.initial_price,
            vol_halflife_events=config.vol_halflife_events,
            initial_sigma_abs=config.tick_size,
        )
        self.intensity = IntensityEstimator(
            tick_size=config.tick_size,
            a_prior=config.a_prior,
            k_prior_per_tick=config.k_prior_per_tick,
        )
        self._last_quote_ns: int = 0
        self._last_bid_depth: float | None = None
        self._last_ask_depth: float | None = None

    def observe_trade(self, *, ts_sim_ns: int, side: Side, price: float, qty: int) -> None:
        """Feed public aggressive trade strictly at `ts_sim_ns`."""
        self.features.on_trade(ts_sim_ns=ts_sim_ns, side=side, price=price, qty=qty)

    def observe_own_fill(self, fill: Fill) -> None:
        """Record fill exposure against most recent resting depth for online `(A, k)`."""
        if fill.side == Side.BUY and self._last_bid_depth is not None:
            dwell_s = max(1e-3, (fill.ts_sim_ns - self._last_quote_ns) / 1_000_000_000.0)
            self.intensity.bid.observe(
                depth_price=self._last_bid_depth, filled=True, dwell_s=dwell_s
            )
        elif fill.side == Side.SELL and self._last_ask_depth is not None:
            dwell_s = max(1e-3, (fill.ts_sim_ns - self._last_quote_ns) / 1_000_000_000.0)
            self.intensity.ask.observe(
                depth_price=self._last_ask_depth, filled=True, dwell_s=dwell_s
            )

    def decide(self, snap: BookSnapshot, *, inventory: int) -> PolicyDecision:
        """Compute causal two-sided quotes from current book snapshot and inventory."""
        if self._last_quote_ns > 0 and snap.ts_sim_ns > self._last_quote_ns:
            dwell_s = (snap.ts_sim_ns - self._last_quote_ns) / 1_000_000_000.0
            if self._last_bid_depth is not None:
                self.intensity.bid.observe(
                    depth_price=self._last_bid_depth, filled=False, dwell_s=dwell_s
                )
            if self._last_ask_depth is not None:
                self.intensity.ask.observe(
                    depth_price=self._last_ask_depth, filled=False, dwell_s=dwell_s
                )

        self.features.on_book(snap)
        feat = self.features.snapshot_features(snap)
        fv = self.fairvalue.update(snap, feat)
        intens = self.intensity.estimate()

        if self.config.mode == "AS":
            _, d_b, d_a = avellaneda_stoikov_offsets(
                s_hat=fv.s_hat,
                inventory=inventory,
                sigma=fv.sigma_hat,
                gamma=self.config.gamma,
                k=0.5 * (intens.k_bid + intens.k_ask),
                tau_s=self.config.tau_s,
            )
        else:
            d_b, d_a, _ = glft_offsets(
                inventory=inventory,
                sigma=fv.sigma_hat,
                gamma=self.config.gamma,
                a_bid=intens.a_bid,
                k_bid=intens.k_bid,
                a_ask=intens.a_ask,
                k_ask=intens.k_ask,
            )

        target = snap_and_sanitize_quotes(
            s_hat=fv.s_hat,
            delta_bid=d_b,
            delta_ask=d_a,
            inventory=inventory,
            q_max=self.config.q_max,
            lot_size=self.config.lot_size,
            tick_size=self.config.tick_size,
            bid_lots=self.config.quote_lots,
            ask_lots=self.config.quote_lots,
            collar_ticks=self.config.collar_ticks,
        )

        self._last_quote_ns = snap.ts_sim_ns
        self._last_bid_depth = (
            max(0.0, fv.s_hat - target.bid_price) if target.bid_price is not None else None
        )
        self._last_ask_depth = (
            max(0.0, target.ask_price - fv.s_hat) if target.ask_price is not None else None
        )

        quote = Quote(
            bid_price=target.bid_price,
            bid_qty=target.bid_qty,
            ask_price=target.ask_price,
            ask_qty=target.ask_qty,
            ts_sim_ns=snap.ts_sim_ns,
        )
        return PolicyDecision(
            quote=quote,
            target=target,
            fair_value=fv,
            intensity=intens,
            features=feat,
        )
