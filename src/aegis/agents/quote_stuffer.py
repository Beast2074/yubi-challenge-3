"""Quote-stuffer / spoofer adversary distorting L1-L3 queue imbalance and mid-price."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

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
from aegis.core.types import OrderType, Side


class QuoteStufferConfig(BaseModel):
    """Validated parameters for `QuoteStuffer`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    layers: int = Field(default=3, ge=1)
    layer_lots: int = Field(default=20, ge=1)
    hit_lots: int = Field(default=4, ge=1)
    lift_cycles: int = Field(default=2, ge=1)
    max_inventory: int = Field(default=80, ge=1)


class QuoteStuffer(BaseAgent):
    """Posts layered inside-touch spoof orders to pull mid/microprice, then cancels and hits."""

    def __init__(
        self,
        agent_id: str,
        rng: np.random.Generator,
        config: QuoteStufferConfig | None = None,
    ) -> None:
        super().__init__(agent_id, rng)
        self.config = config or QuoteStufferConfig()
        self._spoof_side: Side = Side.BUY
        self._cycle_step: int = 0

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        """Alternate layered spoof placement (pulling touch) with cancel-and-snipe reversal."""
        del oracle
        actions: list[AgentAction] = [
            CancelAction(order_id=o.order_id) for o in view.resting_orders
        ]

        if self._cycle_step == 0:
            cap = self.config.max_inventory
            if view.inventory > cap // 2:
                self._spoof_side = Side.SELL
            elif view.inventory < -(cap // 2):
                self._spoof_side = Side.BUY
            else:
                self._spoof_side = Side.BUY if float(self.rng.uniform()) < 0.5 else Side.SELL

        if self._cycle_step < self.config.lift_cycles:
            self._cycle_step += 1
            ref_mid = view.mid_price if view.mid_price is not None else view.last_mid_price
            cap = self.config.max_inventory
            spoof_total = self.config.layers * self.config.layer_lots * view.lot_size
            if self._spoof_side == Side.BUY and view.inventory + spoof_total > cap:
                return actions
            if self._spoof_side == Side.SELL and view.inventory - spoof_total < -cap:
                return actions

            if self._cycle_step == 1:
                if (
                    self._spoof_side == Side.BUY
                    and view.best_ask is not None
                    and view.inventory <= cap // 2
                ):
                    l1_ask = view.snapshot.asks[0].qty if view.snapshot.asks else view.lot_size
                    nudge_q = min(
                        l1_ask, self.config.layer_lots * view.lot_size, cap - view.inventory
                    )
                    if nudge_q >= view.lot_size:
                        actions.append(
                            SubmitAction(
                                self.make_order(
                                    side=Side.BUY,
                                    price=snap_ask(view.best_ask, view.tick_size),
                                    qty=nudge_q,
                                    order_type=OrderType.IOC,
                                    ts_sim_ns=ts_ns,
                                )
                            )
                        )
                elif (
                    self._spoof_side == Side.SELL
                    and view.best_bid is not None
                    and view.inventory >= -(cap // 2)
                ):
                    l1_bid = view.snapshot.bids[0].qty if view.snapshot.bids else view.lot_size
                    nudge_q = min(
                        l1_bid, self.config.layer_lots * view.lot_size, cap + view.inventory
                    )
                    if nudge_q >= view.lot_size:
                        actions.append(
                            SubmitAction(
                                self.make_order(
                                    side=Side.SELL,
                                    price=snap_bid(view.best_bid, view.tick_size),
                                    qty=nudge_q,
                                    order_type=OrderType.IOC,
                                    ts_sim_ns=ts_ns,
                                )
                            )
                        )

            for lvl in range(self.config.layers):
                if self._spoof_side == Side.BUY:
                    ref_b = (
                        view.best_bid
                        if view.best_bid is not None
                        else snap_bid(max(view.tick_size, ref_mid - view.tick_size), view.tick_size)
                    )
                    top = (
                        min(
                            ref_b + view.tick_size,
                            snap_bid(
                                max(view.tick_size, view.best_ask - view.tick_size), view.tick_size
                            ),
                        )
                        if view.best_ask is not None
                        else ref_b
                    )
                    price = snap_bid(
                        max(view.tick_size, top - lvl * view.tick_size), view.tick_size
                    )
                else:
                    ref_a = (
                        view.best_ask
                        if view.best_ask is not None
                        else snap_ask(ref_mid + view.tick_size, view.tick_size)
                    )
                    top = (
                        max(
                            ref_a - view.tick_size,
                            snap_ask(view.best_bid + view.tick_size, view.tick_size),
                        )
                        if view.best_bid is not None
                        else ref_a
                    )
                    price = snap_ask(top + lvl * view.tick_size, view.tick_size)
                actions.append(
                    SubmitAction(
                        self.make_order(
                            side=self._spoof_side,
                            price=price,
                            qty=self.config.layer_lots * view.lot_size,
                            order_type=OrderType.POST_ONLY,
                            ts_sim_ns=ts_ns,
                        )
                    )
                )
            return actions

        # Trap phase: spoof orders cancelled above; hit the lifted MM quote on the spoofed side
        self._cycle_step = 0
        if self._spoof_side == Side.BUY and view.best_bid is not None:
            actions.append(
                SubmitAction(
                    self.make_order(
                        side=Side.SELL,
                        price=snap_bid(
                            max(view.tick_size, view.best_bid - view.tick_size), view.tick_size
                        ),
                        qty=self.config.hit_lots * view.lot_size,
                        order_type=OrderType.IOC,
                        ts_sim_ns=ts_ns,
                    )
                )
            )
        elif self._spoof_side == Side.SELL and view.best_ask is not None:
            actions.append(
                SubmitAction(
                    self.make_order(
                        side=Side.BUY,
                        price=snap_ask(view.best_ask + view.tick_size, view.tick_size),
                        qty=self.config.hit_lots * view.lot_size,
                        order_type=OrderType.IOC,
                        ts_sim_ns=ts_ns,
                    )
                )
            )
        return actions
