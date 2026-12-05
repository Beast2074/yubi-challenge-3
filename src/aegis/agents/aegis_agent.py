"""Full AEGIS-MM execution agent composing Strategy -> RiskGovernor -> OMS."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from aegis.agents.base import (
    AgentAction,
    BaseAgent,
    CancelAction,
    OracleView,
    PublicMarketView,
    SubmitAction,
    snap_ask,
    snap_bid,
)
from aegis.core.config import AegisConfig, RiskConfig
from aegis.core.types import Fill, Order, Quote, Side
from aegis.exchange.models import RestingOrder
from aegis.oms.ledger import PositionLedger
from aegis.oms.order_fsm import OrderFSM
from aegis.risk.governor import (
    ApprovedOrderSpec,
    GovernorDecision,
    GovernorState,
    evaluate_risk,
    initial_governor_state,
)
from aegis.strategy.bandit import AdaptationDecision, AdaptiveController
from aegis.strategy.policy import AegisPolicy, PolicyConfig, PolicyDecision
from aegis.toxicity.model import (
    OnlineToxicityEstimator,
    ToxicityWeights,
    default_tier0_prior_weights,
)

DEFAULT_TOXICITY_WEIGHTS_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "agents" / "toxicity_weights.json"
)


def _passive_sanitize(
    decision: PolicyDecision,
    view: PublicMarketView,
) -> Quote:
    """Keep target quote passive against top-of-book without mutating strategy internals."""
    bid_p = decision.quote.bid_price
    bid_q = decision.quote.bid_qty
    ask_p = decision.quote.ask_price
    ask_q = decision.quote.ask_qty

    if bid_p is not None and view.best_ask is not None and bid_p >= view.best_ask - 1e-9:
        if view.best_ask <= view.tick_size + 1e-12:
            bid_p = None
            bid_q = 0
        else:
            bid_p = snap_bid(view.best_ask - view.tick_size, view.tick_size)
    if ask_p is not None and view.best_bid is not None and ask_p <= view.best_bid + 1e-9:
        ask_p = snap_ask(view.best_bid + view.tick_size, view.tick_size)
    if bid_p is not None and ask_p is not None and bid_p >= ask_p - 1e-9:
        ask_p = snap_ask(bid_p + view.tick_size, view.tick_size)
    return Quote(
        bid_price=bid_p,
        bid_qty=bid_q,
        ask_price=ask_p,
        ask_qty=ask_q,
        ts_sim_ns=decision.quote.ts_sim_ns,
    )


class AegisAgent(BaseAgent):
    """Risk-governed execution agent uniting `AegisPolicy`, `RiskGovernor`, and `OrderFSM`."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        *,
        config: AegisConfig,
        policy_config: PolicyConfig | None = None,
        use_toxicity: bool = True,
        toxicity_weights: ToxicityWeights | None = None,
        enable_bandit: bool = True,
        enable_pi: bool = True,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config
        self.risk_config: RiskConfig = config.risk
        self.starting_capital = float(config.scenario.starting_capital)
        p_cfg = policy_config or PolicyConfig(
            mode="GLFT",
            tick_size=config.scenario.tick_size,
            lot_size=config.scenario.lot_size,
            initial_price=config.scenario.initial_price,
            q_max=config.risk.q_max,
            gamma=config.agent.gamma_prior_grid[min(1, len(config.agent.gamma_prior_grid) - 1)],
            vol_halflife_events=config.agent.ewma_vol_halflife_events,
            collar_ticks=config.risk.price_collar_ticks,
            use_toxicity=use_toxicity,
            theta_pull=config.agent.theta_pull,
            theta_resume=config.agent.theta_resume,
            toxicity_min_dwell_s=config.agent.toxicity_min_dwell_s,
            size_scaling_beta=config.agent.size_scaling_beta,
            toxicity_theta_ticks=config.agent.toxicity_theta_ticks,
        )
        weights = toxicity_weights
        if weights is None:
            weights = (
                ToxicityWeights.load(DEFAULT_TOXICITY_WEIGHTS_PATH)
                if DEFAULT_TOXICITY_WEIGHTS_PATH.is_file()
                else default_tier0_prior_weights()
            )
        tox_est = (
            OnlineToxicityEstimator(
                weights,
                horizon_ms=config.agent.toxicity_horizon_ms,
                theta_ticks=config.agent.toxicity_theta_ticks,
                tick_size=config.scenario.tick_size,
            )
            if p_cfg.use_toxicity
            else None
        )
        self.policy = AegisPolicy(p_cfg, toxicity_estimator=tox_est)
        self.controller = AdaptiveController(
            rng,
            window_sim_seconds=config.agent.bandit_window_sim_seconds,
            fill_rate_band_per_min=config.agent.fill_rate_band_per_min,
            enable_bandit=enable_bandit,
            enable_pi=enable_pi,
        )
        self.fsm = OrderFSM(ghost_grace_ns=50_000_000)
        self.ledger = PositionLedger(starting_capital=self.starting_capital)
        self.gov_state: GovernorState = initial_governor_state(
            self.risk_config, self.starting_capital
        )
        self.last_md_ns: int = 0
        self.last_decision: PolicyDecision | None = None
        self.last_governor: GovernorDecision | None = None
        self.last_adaptation: AdaptationDecision | None = None
        self.decisions_count: int = 0
        self.risk_reasons_seen: list[str] = []

    def on_trade(self, trade: Fill) -> None:
        """Observe causal public aggressive trade tape."""
        self.last_md_ns = max(self.last_md_ns, trade.ts_sim_ns)
        self.policy.observe_trade(
            ts_sim_ns=trade.ts_sim_ns,
            side=trade.side,
            price=trade.price,
            qty=trade.qty,
        )

    def on_fill(self, fill: Fill) -> None:
        """Apply idempotent OMS & ledger fill accounting and intensity feedback."""
        applied = self.ledger.apply_fill(fill)
        self.fsm.on_fill(fill)
        if applied:
            self.policy.observe_own_fill(fill)
            self.controller.observe_fill_for_window()

    def on_reject(self, order: Order) -> None:
        """Clear rejected pending orders promptly from OMS exposure."""
        self.fsm.on_reject(order.client_order_id, order.ts_sim_ns, "exchange_reject")

    def _single_resting(
        self, resting: tuple[RestingOrder, ...], side: Side
    ) -> tuple[float, int] | None:
        orders = [o for o in resting if o.side == side]
        if len(orders) == 1:
            return orders[0].price, orders[0].remaining_qty
        return None

    def _cancel_side(
        self,
        ts_ns: int,
        resting: tuple[RestingOrder, ...],
        side: Side,
        actions: list[AgentAction],
    ) -> None:
        for o in resting:
            if o.side == side:
                self.fsm.mark_pending_cancel(o.order_id, ts_ns)
                actions.append(CancelAction(order_id=o.order_id))

    def _submit_spec(
        self,
        ts_ns: int,
        spec: ApprovedOrderSpec,
        actions: list[AgentAction],
        pol_dec: PolicyDecision | None = None,
    ) -> None:
        order: Order = self.make_order(
            side=spec.side,
            price=spec.price,
            qty=spec.qty,
            order_type=spec.order_type,
            ts_sim_ns=ts_ns,
        )
        self.fsm.register_submit(order)
        if pol_dec is not None:
            self.policy.record_submitted_order(
                client_order_id=order.client_order_id, side=spec.side, decision=pol_dec
            )
        actions.append(SubmitAction(order=order))

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        del oracle
        self.last_md_ns = max(self.last_md_ns, view.ts_sim_ns)
        recon = self.fsm.reconcile(view.resting_orders, ts_sim_ns=ts_ns)
        ref_price = view.mid_price if view.mid_price is not None else view.last_mid_price
        equity = self.ledger.equity(ref_price)

        last_dec = self.last_decision
        adapt = self.controller.step(
            ts_sim_ns=ts_ns,
            equity=equity,
            inventory=self.ledger.inventory,
            sigma_hat=last_dec.fair_value.sigma_hat if last_dec else view.tick_size,
            tick_size=view.tick_size,
            vol_ratio=last_dec.features.vol_ratio if last_dec else 1.0,
            p_tox_max=max(last_dec.p_tox_bid, last_dec.p_tox_ask) if last_dec else 0.0,
            spread_z=last_dec.features.spread_z if last_dec else 0.0,
            quoting_active=len(view.resting_orders) > 0,
        )
        self.last_adaptation = adapt

        pol_dec = self.policy.decide(
            view.snapshot,
            inventory=self.ledger.inventory,
            gamma_mult=adapt.arm.gamma_mult,
            toxicity_aggr=adapt.arm.toxicity_aggr,
            spread_mult=adapt.spread_mult,
            enforce_uptime_floor=adapt.enforce_uptime_floor,
            arm_id=adapt.arm.arm_id,
            regime=adapt.regime,
        )
        for mo_t in pol_dec.matured_markouts_ticks:
            self.controller.record_matured_markout_ticks(mo_t)
        self.last_decision = pol_dec
        self.decisions_count += 1

        passive_quote = _passive_sanitize(pol_dec, view)
        rest_bid = self._single_resting(view.resting_orders, Side.BUY)
        rest_ask = self._single_resting(view.resting_orders, Side.SELL)

        # RiskGovernor executes LAST and cannot be bypassed
        gov = evaluate_risk(
            self.gov_state,
            ts_sim_ns=ts_ns,
            quote=passive_quote,
            exposure=self.fsm.in_flight_exposure(self.ledger.inventory),
            ref_price=ref_price,
            tick_size=view.tick_size,
            lot_size=view.lot_size,
            equity=equity,
            starting_capital=self.starting_capital,
            last_market_data_ns=self.last_md_ns,
            connected=True,
            reconciliation_ok=recon.ok,
            total_cancels=self.fsm.total_cancels_requested,
            total_fills=self.ledger.fill_count,
            config=self.risk_config,
            quote_changed=True,
            resting_bid=rest_bid,
            resting_ask=rest_ask,
        )
        self.gov_state = gov.new_state
        self.last_governor = gov
        if gov.reasons:
            self.risk_reasons_seen.extend(gov.reasons)

        actions: list[AgentAction] = []
        if gov.cancel_all:
            for o in view.resting_orders:
                self.fsm.mark_pending_cancel(o.order_id, ts_ns)
                actions.append(CancelAction(order_id=o.order_id))
            if gov.unwind_ioc is not None:
                self._submit_spec(ts_ns, gov.unwind_ioc, actions)
            return actions

        throttled = any(
            r in {"min_quote_dwell", "rate_limit_exceeded", "cancel_to_fill_limit"}
            for r in gov.reasons
        )

        if not gov.keep_bid:
            if gov.approved_bid is not None or not throttled:
                self._cancel_side(ts_ns, view.resting_orders, Side.BUY, actions)
            if gov.approved_bid is not None:
                self._submit_spec(ts_ns, gov.approved_bid, actions, pol_dec)

        if not gov.keep_ask:
            if gov.approved_ask is not None or not throttled:
                self._cancel_side(ts_ns, view.resting_orders, Side.SELL, actions)
            if gov.approved_ask is not None:
                self._submit_spec(ts_ns, gov.approved_ask, actions, pol_dec)

        return actions
