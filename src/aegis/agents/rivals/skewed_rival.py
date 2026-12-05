"""Rival market maker 2: queue-imbalance skewing rival."""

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


class SkewedRivalMM(BaseAgent):
    """Rival MM tilting quotes toward L1 queue imbalance with 2-tick base half-spread."""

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
        bids, asks = view.snapshot.bids, view.snapshot.asks
        bq = bids[0].qty if bids else 1
        aq = asks[0].qty if asks else 1
        imb = (bq - aq) / max(1, bq + aq)
        mid = view.mid_price if view.mid_price is not None else view.last_mid_price
        fair = mid + 1.5 * imb * view.tick_size - 0.02 * view.inventory * view.tick_size
        bid = snap_bid(max(view.tick_size, fair - 2.0 * view.tick_size), view.tick_size)
        ask = snap_ask(fair + 2.0 * view.tick_size, view.tick_size)
        if bid >= ask:
            ask = snap_ask(bid + view.tick_size, view.tick_size)
        return _requote_pair(self, ts_ns, view, bid, ask, quote_lots=1, q_max=self.q_max)
