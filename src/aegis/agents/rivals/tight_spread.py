"""Rival market maker 1: tight-spread top-of-book challenger."""

from __future__ import annotations

import numpy as np

from aegis.agents.base import (
    AgentAction,
    BaseAgent,
    OracleView,
    PublicMarketView,
    snap_ask,
    snap_bid,
)
from aegis.agents.baselines import _requote_pair


class TightSpreadRivalMM(BaseAgent):
    """Aggressive rival MM quoting 1 tick around mid with tight inventory tolerance."""

    def __init__(self, agent_id: str, rng: np.random.Generator, *, q_max: int = 40) -> None:
        super().__init__(agent_id, rng)
        self.q_max = q_max

    def on_step(
        self,
        ts_ns: int,
        view: PublicMarketView,
        oracle: OracleView | None = None,
    ) -> list[AgentAction]:
        del oracle
        mid = view.mid_price if view.mid_price is not None else view.last_mid_price
        skew = (view.inventory / max(1, self.q_max)) * 2.0 * view.tick_size
        fair = mid - skew
        bid = snap_bid(max(view.tick_size, fair - view.tick_size), view.tick_size)
        ask = snap_ask(fair + view.tick_size, view.tick_size)
        if bid >= ask:
            ask = snap_ask(bid + view.tick_size, view.tick_size)
        return _requote_pair(self, ts_ns, view, bid, ask, quote_lots=1, q_max=self.q_max)
