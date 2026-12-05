"""Incremental O(1) causal microstructure features using fixed-size ring buffers.

Invariants:
    - All updates are strictly causal (`ts_sim_ns` non-decreasing).
    - Ring buffers have bounded fixed capacity (zero unbounded memory growth).
    - Numba-accelerated numeric helpers avoid allocation on hot paths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np

from aegis.core.types import BookSnapshot, Side

FEATURE_NAMES: tuple[str, ...] = (
    "ofi_norm",
    "queue_imb_l1",
    "queue_imb_l3",
    "trade_imb_10",
    "trade_imb_50",
    "trade_imb_200",
    "trade_imb_ewma",
    "trade_size_z",
    "spread_z",
    "vol_ratio",
    "hawkes_buy",
    "hawkes_sell",
    "time_since_trade_s",
    "sweep_depth_ticks",
    "book_update_rate",
    "own_markout_ewma_bid",
    "own_markout_ewma_ask",
    "vpin",
)


@numba.njit(cache=True)
def _ring_push_signed(
    buf: np.ndarray,
    idx: int,
    count: int,
    running_sum: float,
    running_abs_sum: float,
    signed_val: float,
) -> tuple[int, int, float, float]:
    """Push `signed_val` into fixed circular buffer and update O(1) signed/abs sums."""
    cap = buf.shape[0]
    if count < cap:
        buf[idx] = signed_val
        new_sum = running_sum + signed_val
        new_abs = running_abs_sum + abs(signed_val)
        new_count = count + 1
    else:
        old = buf[idx]
        buf[idx] = signed_val
        new_sum = running_sum - old + signed_val
        new_abs = running_abs_sum - abs(old) + abs(signed_val)
        new_count = cap
    next_idx = (idx + 1) % cap
    return next_idx, new_count, new_sum, new_abs


@numba.njit(cache=True)
def _imbalance_from_sums(signed_sum: float, abs_sum: float) -> float:
    if abs_sum <= 1e-12:
        return 0.0
    return signed_sum / abs_sum


@dataclass(frozen=True, slots=True)
class FeatureVector:
    """Immutable causal feature vector computed at quote/event time."""

    ts_sim_ns: int
    ofi_norm: float
    queue_imb_l1: float
    queue_imb_l3: float
    trade_imb_10: float
    trade_imb_50: float
    trade_imb_200: float
    trade_imb_ewma: float
    trade_size_z: float
    spread_z: float
    vol_ratio: float
    hawkes_buy: float
    hawkes_sell: float
    time_since_trade_s: float
    sweep_depth_ticks: float
    book_update_rate: float
    own_markout_ewma_bid: float
    own_markout_ewma_ask: float
    vpin: float

    def to_array(self) -> np.ndarray:
        """Convert to float64 numpy array ordered identically to `FEATURE_NAMES`."""
        return np.array(
            [
                self.ofi_norm,
                self.queue_imb_l1,
                self.queue_imb_l3,
                self.trade_imb_10,
                self.trade_imb_50,
                self.trade_imb_200,
                self.trade_imb_ewma,
                self.trade_size_z,
                self.spread_z,
                self.vol_ratio,
                self.hawkes_buy,
                self.hawkes_sell,
                self.time_since_trade_s,
                self.sweep_depth_ticks,
                self.book_update_rate,
                self.own_markout_ewma_bid,
                self.own_markout_ewma_ask,
                self.vpin,
            ],
            dtype=np.float64,
        )


class FeatureTracker:
    """Stateful O(1) incremental feature computer over causal book and trade streams."""

    def __init__(
        self,
        *,
        tick_size: float = 0.01,
        hawkes_beta: float = 10.0,
        vpin_bucket_volume: float = 25.0,
        vpin_buckets: int = 20,
    ) -> None:
        self.tick_size = float(tick_size)
        self.hawkes_beta = float(hawkes_beta)
        self.vpin_bucket_volume = float(vpin_bucket_volume)

        self._prev_bid_p: float | None = None
        self._prev_bid_q: int = 0
        self._prev_ask_p: float | None = None
        self._prev_ask_q: int = 0
        self._ofi_ewma: float = 0.0

        # 3 fixed ring buffers for trade imbalance (10, 50, 200)
        self._tb10 = np.zeros(10, dtype=np.float64)
        self._tb50 = np.zeros(50, dtype=np.float64)
        self._tb200 = np.zeros(200, dtype=np.float64)
        self._tb_idx = [0, 0, 0]
        self._tb_cnt = [0, 0, 0]
        self._tb_sum = [0.0, 0.0, 0.0]
        self._tb_abs = [0.0, 0.0, 0.0]

        self._trade_ewma: float = 0.0
        self._size_mean: float = 1.0
        self._size_var: float = 1.0
        self._spread_mean: float = 2.0 * self.tick_size
        self._spread_var: float = (self.tick_size) ** 2

        self._prev_mid: float | None = None
        self._vol_short_var: float = 0.0
        self._vol_long_var: float = 0.0

        self._hawkes_buy: float = 0.0
        self._hawkes_sell: float = 0.0
        self._last_trade_ns: int = 0
        self._last_trade_price: float | None = None
        self._sweep_depth_ewma: float = 0.0
        self._last_book_ns: int = 0
        self._book_rate_ewma: float = 0.0

        self._own_mo_bid: float = 0.0
        self._own_mo_ask: float = 0.0

        # VPIN ring buffer (benchmark feature only)
        self._vpin_buf = np.zeros(vpin_buckets, dtype=np.float64)
        self._vpin_idx: int = 0
        self._vpin_cnt: int = 0
        self._vpin_sum: float = 0.0
        self._cur_bucket_buy: float = 0.0
        self._cur_bucket_sell: float = 0.0

        self._last_ts_ns: int = 0

    def _check_causal(self, ts_sim_ns: int) -> None:
        if ts_sim_ns < self._last_ts_ns:
            raise ValueError(f"Non-causal timestamp: {ts_sim_ns} < {self._last_ts_ns}")
        self._last_ts_ns = ts_sim_ns

    def on_book(self, snap: BookSnapshot) -> None:
        """Update O(1) book-derived features from a causal `BookSnapshot`."""
        self._check_causal(snap.ts_sim_ns)
        dt_s = max(1e-6, (snap.ts_sim_ns - self._last_book_ns) / 1_000_000_000.0)
        if self._last_book_ns > 0:
            inst_rate = min(5000.0, 1.0 / dt_s)
            self._book_rate_ewma = 0.95 * self._book_rate_ewma + 0.05 * inst_rate
        self._last_book_ns = snap.ts_sim_ns

        bp = snap.bids[0].price if snap.bids else None
        bq = snap.bids[0].qty if snap.bids else 0
        ap = snap.asks[0].price if snap.asks else None
        aq = snap.asks[0].qty if snap.asks else 0

        ofi = 0.0
        if bp is not None and self._prev_bid_p is not None:
            if bp > self._prev_bid_p + 1e-12:
                ofi += bq
            elif abs(bp - self._prev_bid_p) <= 1e-12:
                ofi += bq - self._prev_bid_q
            else:
                ofi -= self._prev_bid_q
        if ap is not None and self._prev_ask_p is not None:
            if ap < self._prev_ask_p - 1e-12:
                ofi -= aq
            elif abs(ap - self._prev_ask_p) <= 1e-12:
                ofi -= aq - self._prev_ask_q
            else:
                ofi += self._prev_ask_q
        self._prev_bid_p, self._prev_bid_q = bp, bq
        self._prev_ask_p, self._prev_ask_q = ap, aq

        l1_denom = max(1, bq + aq)
        self._ofi_ewma = 0.8 * self._ofi_ewma + 0.2 * (ofi / l1_denom)

        if bp is not None and ap is not None:
            spread = max(0.0, ap - bp)
            self._spread_mean = 0.98 * self._spread_mean + 0.02 * spread
            diff_sp = spread - self._spread_mean
            self._spread_var = 0.98 * self._spread_var + 0.02 * (diff_sp * diff_sp)

            mid = 0.5 * (bp + ap)
            if self._prev_mid is not None and self._prev_mid > 0.0:
                ret = math.log(mid / self._prev_mid)
                r2 = ret * ret
                self._vol_short_var = 0.90 * self._vol_short_var + 0.10 * r2
                self._vol_long_var = 0.99 * self._vol_long_var + 0.01 * r2
            self._prev_mid = mid

    def on_trade(self, *, ts_sim_ns: int, side: Side, price: float, qty: int) -> None:
        """Update O(1) trade-imbalance, size z-score, Hawkes, sweep, and VPIN features."""
        self._check_causal(ts_sim_ns)
        signed = float(qty) if side == Side.BUY else -float(qty)
        dt_s = (
            max(0.0, (ts_sim_ns - self._last_trade_ns) / 1_000_000_000.0)
            if self._last_trade_ns > 0
            else 1.0
        )
        decay = math.exp(-self.hawkes_beta * min(dt_s, 10.0))
        self._hawkes_buy *= decay
        self._hawkes_sell *= decay
        if side == Side.BUY:
            self._hawkes_buy += 1.0
        else:
            self._hawkes_sell += 1.0

        if self._last_trade_price is not None and dt_s < 0.05:
            ticks_moved = abs(price - self._last_trade_price) / self.tick_size
            self._sweep_depth_ewma = 0.8 * self._sweep_depth_ewma + 0.2 * ticks_moved
        else:
            self._sweep_depth_ewma *= 0.8
        self._last_trade_price = price
        self._last_trade_ns = ts_sim_ns

        for i, buf in enumerate((self._tb10, self._tb50, self._tb200)):
            ni, nc, ns, na = _ring_push_signed(
                buf, self._tb_idx[i], self._tb_cnt[i], self._tb_sum[i], self._tb_abs[i], signed
            )
            self._tb_idx[i], self._tb_cnt[i], self._tb_sum[i], self._tb_abs[i] = ni, nc, ns, na

        self._trade_ewma = 0.9 * self._trade_ewma + 0.1 * (1.0 if side == Side.BUY else -1.0)
        q_f = float(qty)
        self._size_mean = 0.98 * self._size_mean + 0.02 * q_f
        ds = q_f - self._size_mean
        self._size_var = 0.98 * self._size_var + 0.02 * (ds * ds)

        # Update VPIN bucket
        if side == Side.BUY:
            self._cur_bucket_buy += q_f
        else:
            self._cur_bucket_sell += q_f
        if self._cur_bucket_buy + self._cur_bucket_sell >= self.vpin_bucket_volume:
            tot = self._cur_bucket_buy + self._cur_bucket_sell
            imb = abs(self._cur_bucket_buy - self._cur_bucket_sell) / max(1e-9, tot)
            cap = self._vpin_buf.shape[0]
            if self._vpin_cnt < cap:
                self._vpin_buf[self._vpin_idx] = imb
                self._vpin_sum += imb
                self._vpin_cnt += 1
            else:
                self._vpin_sum += imb - float(self._vpin_buf[self._vpin_idx])
                self._vpin_buf[self._vpin_idx] = imb
            self._vpin_idx = (self._vpin_idx + 1) % cap
            self._cur_bucket_buy = 0.0
            self._cur_bucket_sell = 0.0

    def on_matured_markout(self, *, side: Side, markout: float) -> None:
        """Update per-side tick-normalized EWMA markout strictly post-horizon."""
        mo_ticks = max(-10.0, min(10.0, markout / max(1e-9, self.tick_size)))
        if side == Side.BUY:
            self._own_mo_bid = 0.85 * self._own_mo_bid + 0.15 * mo_ticks
        else:
            self._own_mo_ask = 0.85 * self._own_mo_ask + 0.15 * mo_ticks

    def snapshot_features(self, snap: BookSnapshot) -> FeatureVector:
        """Compute current causal `FeatureVector` without reading beyond `snap.ts_sim_ns`."""
        self._check_causal(snap.ts_sim_ns)
        bq1 = snap.bids[0].qty if snap.bids else 0
        aq1 = snap.asks[0].qty if snap.asks else 0
        q_imb_l1 = (bq1 - aq1) / (bq1 + aq1) if (bq1 + aq1) > 0 else 0.0

        bq3 = sum(lvl.qty for lvl in snap.bids[:3])
        aq3 = sum(lvl.qty for lvl in snap.asks[:3])
        q_imb_l3 = (bq3 - aq3) / (bq3 + aq3) if (bq3 + aq3) > 0 else 0.0

        bp = snap.bids[0].price if snap.bids else None
        ap = snap.asks[0].price if snap.asks else None
        cur_spread = (ap - bp) if (bp is not None and ap is not None) else self._spread_mean
        spread_z = (cur_spread - self._spread_mean) / max(1e-6, math.sqrt(self._spread_var))
        size_z = (1.0 - self._size_mean) / max(1e-6, math.sqrt(self._size_var))
        vol_ratio = (
            math.sqrt(self._vol_short_var / max(1e-16, self._vol_long_var))
            if self._vol_long_var > 1e-16
            else 1.0
        )
        dt_trade_s = (
            max(0.0, (snap.ts_sim_ns - self._last_trade_ns) / 1_000_000_000.0)
            if self._last_trade_ns > 0
            else 10.0
        )
        decay_t = math.exp(-self.hawkes_beta * min(dt_trade_s, 10.0))
        vpin_val = self._vpin_sum / self._vpin_cnt if self._vpin_cnt > 0 else 0.0

        return FeatureVector(
            ts_sim_ns=snap.ts_sim_ns,
            ofi_norm=max(-5.0, min(5.0, self._ofi_ewma)),
            queue_imb_l1=q_imb_l1,
            queue_imb_l3=q_imb_l3,
            trade_imb_10=_imbalance_from_sums(self._tb_sum[0], self._tb_abs[0]),
            trade_imb_50=_imbalance_from_sums(self._tb_sum[1], self._tb_abs[1]),
            trade_imb_200=_imbalance_from_sums(self._tb_sum[2], self._tb_abs[2]),
            trade_imb_ewma=self._trade_ewma,
            trade_size_z=max(-5.0, min(5.0, size_z)),
            spread_z=max(-5.0, min(5.0, spread_z)),
            vol_ratio=min(10.0, vol_ratio),
            hawkes_buy=self._hawkes_buy * decay_t,
            hawkes_sell=self._hawkes_sell * decay_t,
            time_since_trade_s=min(60.0, dt_trade_s),
            sweep_depth_ticks=self._sweep_depth_ewma,
            book_update_rate=self._book_rate_ewma,
            own_markout_ewma_bid=self._own_mo_bid,
            own_markout_ewma_ask=self._own_mo_ask,
            vpin=vpin_val,
        )
