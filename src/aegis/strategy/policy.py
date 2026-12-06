"""Pure-function strategy policy pipeline (Features -> FairValue -> Intensity -> GLFT).

Invariants:
    - `decide()` is deterministic and causal: depends solely on current `StrategyState`
      and events with `ts_sim_ns <= event.ts_sim_ns` (`INV-09`).
    - Never reads wall-clock time, global RNG, or latent fundamental prices.
    - Output quotes obey tick alignment, positive sizes, and `bid < ask` (`INV-05`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from aegis.toxicity.model import OnlineToxicityEstimator, ToxicityPrediction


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
    use_toxicity: bool = False
    theta_pull: float = 0.22
    theta_resume: float = 0.15
    toxicity_min_dwell_s: float = 2.0
    size_scaling_beta: float = 1.0
    toxicity_theta_ticks: float = 0.5
    tox_baseline_p: float = 0.12


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Full explainable quote construction output for decision tracing."""

    quote: Quote
    target: QuoteTarget
    fair_value: FairValueEstimate
    intensity: IntensityEstimate
    features: FeatureVector
    p_tox_bid: float = 0.0
    p_tox_ask: float = 0.0
    tox_tier: str = "OFF"
    bid_pulled: bool = False
    ask_pulled: bool = False
    arm_id: int = 2
    regime: str = "NORMAL"
    spread_mult: float = 1.0
    matured_markouts_ticks: tuple[float, ...] = ()


class AegisPolicy:
    """Causal quoting pipeline composing incremental estimators, toxicity, and GLFT/AS kernels."""

    def __init__(
        self,
        config: PolicyConfig,
        *,
        toxicity_estimator: OnlineToxicityEstimator | None = None,
    ) -> None:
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
        self.toxicity = toxicity_estimator
        self._last_quote_ns: int = 0
        self._last_bid_depth: float | None = None
        self._last_ask_depth: float | None = None
        self._bid_pulled: bool = False
        self._ask_pulled: bool = False
        self._bid_pulled_ns: int = 0
        self._ask_pulled_ns: int = 0
        self._pending_quote_ctx: dict[str, tuple[FeatureVector, float, float]] = {}

    def observe_trade(self, *, ts_sim_ns: int, side: Side, price: float, qty: int) -> None:
        """Feed public aggressive trade strictly at `ts_sim_ns`."""
        self.features.on_trade(ts_sim_ns=ts_sim_ns, side=side, price=price, qty=qty)

    def record_submitted_order(
        self,
        *,
        client_order_id: str,
        side: Side,
        decision: PolicyDecision,
    ) -> None:
        """Bind exact quote-placement feature snapshot to an order ID (`INV-09`)."""
        p_used = decision.p_tox_bid if side == Side.BUY else decision.p_tox_ask
        self._pending_quote_ctx[client_order_id] = (
            decision.features,
            decision.fair_value.microprice,
            p_used,
        )
        if len(self._pending_quote_ctx) > 1024:
            oldest = next(iter(self._pending_quote_ctx))
            self._pending_quote_ctx.pop(oldest, None)

    def observe_own_fill(self, fill: Fill) -> None:
        """Record fill exposure for intensity and enqueue quote-time context for maturation."""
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
        if self.toxicity is not None:
            ctx = self._pending_quote_ctx.get(fill.client_order_id)
            if ctx is not None:
                qf, mid_q, p_q = ctx
                self.toxicity.enqueue_fill_for_maturation(
                    fill_ts_ns=fill.ts_sim_ns,
                    side=fill.side,
                    fill_price=fill.price,
                    mid_at_fill=mid_q,
                    quote_features=qf,
                    pred_prob=p_q,
                )

    def _update_pull_hysteresis(
        self,
        *,
        currently_pulled: bool,
        pulled_since_ns: int,
        p_tox: float,
        ts_sim_ns: int,
    ) -> tuple[bool, int]:
        dwell_ns = int(self.config.toxicity_min_dwell_s * 1_000_000_000)
        if p_tox >= self.config.theta_pull:
            return True, (pulled_since_ns if currently_pulled else ts_sim_ns)
        if currently_pulled:
            if p_tox <= self.config.theta_resume and (ts_sim_ns - pulled_since_ns) >= dwell_ns:
                return False, 0
            return True, pulled_since_ns
        return False, 0

    def decide(
        self,
        snap: BookSnapshot,
        *,
        inventory: int,
        gamma_mult: float = 1.0,
        toxicity_aggr: float = 1.0,
        spread_mult: float = 1.0,
        enforce_uptime_floor: bool = False,
        arm_id: int = 2,
        regime: str = "NORMAL",
    ) -> PolicyDecision:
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

        matured_ticks: list[float] = []
        if self.toxicity is not None and snap.bids and snap.asks:
            cur_mid = 0.5 * (snap.bids[0].price + snap.asks[0].price)
            for mo_side, mo_val in self.toxicity.poll_matured(
                ts_sim_ns=snap.ts_sim_ns, current_mid=cur_mid
            ):
                self.features.on_matured_markout(side=mo_side, markout=mo_val)
                matured_ticks.append(mo_val / max(1e-9, self.config.tick_size))

        self.features.on_book(snap)
        feat = self.features.snapshot_features(snap)
        fv = self.fairvalue.update(snap, feat)
        intens = self.intensity.estimate()
        eff_gamma = max(1e-4, self.config.gamma * gamma_mult)

        if self.config.mode == "AS":
            _, d_b, d_a = avellaneda_stoikov_offsets(
                s_hat=fv.s_hat,
                inventory=inventory,
                sigma=fv.sigma_hat,
                gamma=eff_gamma,
                k=0.5 * (intens.k_bid + intens.k_ask),
                tau_s=self.config.tau_s,
            )
        else:
            d_b, d_a, _ = glft_offsets(
                inventory=inventory,
                sigma=fv.sigma_hat,
                gamma=eff_gamma,
                a_bid=intens.a_bid,
                k_bid=intens.k_bid,
                a_ask=intens.a_ask,
                k_ask=intens.k_ask,
            )

        p_bid, p_ask, tox_tier = 0.0, 0.0, "OFF"
        bid_lots = self.config.quote_lots
        ask_lots = self.config.quote_lots
        if self.config.use_toxicity and self.toxicity is not None:
            tox_pred: ToxicityPrediction = self.toxicity.predict(feat)
            p_bid, p_ask, tox_tier = tox_pred.p_bid, tox_pred.p_ask, tox_pred.tier
            denom = max(0.05, 1.0 - self.config.tox_baseline_p)
            excess_b = max(0.0, p_bid - self.config.tox_baseline_p) / denom
            excess_a = max(0.0, p_ask - self.config.tox_baseline_p) / denom
            adv_move = max(
                self.config.tick_size,
                2.0
                * (self.config.toxicity_theta_ticks * self.config.tick_size + 0.5 * fv.sigma_hat),
            )
            # Glosten-Milgrom toxicity spread premium & exponential size scaling
            d_b += excess_b * adv_move * toxicity_aggr
            d_a += excess_a * adv_move * toxicity_aggr
            bid_lots = max(
                1,
                round(self.config.quote_lots * math.exp(-self.config.size_scaling_beta * excess_b)),
            )
            ask_lots = max(
                1,
                round(self.config.quote_lots * math.exp(-self.config.size_scaling_beta * excess_a)),
            )
            self._bid_pulled, self._bid_pulled_ns = self._update_pull_hysteresis(
                currently_pulled=self._bid_pulled,
                pulled_since_ns=self._bid_pulled_ns,
                p_tox=p_bid,
                ts_sim_ns=snap.ts_sim_ns,
            )
            self._ask_pulled, self._ask_pulled_ns = self._update_pull_hysteresis(
                currently_pulled=self._ask_pulled,
                pulled_since_ns=self._ask_pulled_ns,
                p_tox=p_ask,
                ts_sim_ns=snap.ts_sim_ns,
            )
            # Never silence both sides simultaneously on toxicity (widen safer side instead)
            if self._bid_pulled and self._ask_pulled:
                if p_bid > p_ask or (abs(p_bid - p_ask) <= 1e-9 and inventory >= 0):
                    self._ask_pulled = False
                    self._ask_pulled_ns = 0
                    d_a += adv_move * toxicity_aggr
                else:
                    self._bid_pulled = False
                    self._bid_pulled_ns = 0
                    d_b += adv_move * toxicity_aggr
            if enforce_uptime_floor:
                self._bid_pulled = False
                self._ask_pulled = False
            if self._bid_pulled:
                bid_lots = 0
            if self._ask_pulled:
                ask_lots = 0

        d_b *= max(0.5, spread_mult)
        d_a *= max(0.5, spread_mult)

        target = snap_and_sanitize_quotes(
            s_hat=fv.s_hat,
            delta_bid=d_b,
            delta_ask=d_a,
            inventory=inventory,
            q_max=self.config.q_max,
            lot_size=self.config.lot_size,
            tick_size=self.config.tick_size,
            bid_lots=bid_lots,
            ask_lots=ask_lots,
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
            p_tox_bid=p_bid,
            p_tox_ask=p_ask,
            tox_tier=tox_tier,
            bid_pulled=self._bid_pulled,
            ask_pulled=self._ask_pulled,
            arm_id=arm_id,
            regime=regime,
            spread_mult=spread_mult,
            matured_markouts_ticks=tuple(matured_ticks),
        )
