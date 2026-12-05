"""Causal Tier-1 online toxicity model, calibration, ECE monitor, and Tier-0 fallback.

Runtime-safe (NumPy + Numba only; zero scikit-learn / scipy imports).

Invariants (`INV-09`, `INV-12`):
    - Predictions depend only on quote-placement features (`ts_sim_ns` causal).
    - Online Platt recalibration & feature markout updates happen strictly after
      `ts_sim_ns >= fill_ts_ns + toxicity_horizon_ms`.
    - Rolling ECE breach or non-finite values deterministically fall back to Tier 0 rules.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numba
import numpy as np

from aegis.core.types import Side
from aegis.strategy.features import FEATURE_NAMES, FeatureVector

# Indices inside raw FeatureVector array (`FEATURE_NAMES`) that flip sign by maker fill side:
# ASK fill (maker sells) loses if future price rises (+flow); BID fill (maker buys) loses on -flow.
_DIRECTIONAL_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
NUM_TOXICITY_FEATURES = (
    len(FEATURE_NAMES) + 1
)  # Replace raw hawkes pair with net+total + side markout


@numba.njit(cache=True)
def _sigmoid_scalar(z: float) -> float:
    if z >= 30.0:
        return 1.0 - 1e-13
    if z <= -30.0:
        return 1e-13
    return 1.0 / (1.0 + math.exp(-z))


@numba.njit(cache=True)
def _linear_logit_numba(
    x: np.ndarray, mean: np.ndarray, scale: np.ndarray, weights: np.ndarray, bias: float
) -> float:
    acc = bias
    for i in range(weights.shape[0]):
        s = scale[i]
        z_i = (x[i] - mean[i]) / (s if s > 1e-9 else 1.0)
        if z_i > 5.0:
            z_i = 5.0
        elif z_i < -5.0:
            z_i = -5.0
        acc += weights[i] * z_i
    return acc


def encode_side_aligned_features(fv: FeatureVector, side: Side) -> np.ndarray:
    """Transform `FeatureVector` into fixed side-aligned vector where positive = toxic flow."""
    sign = 1.0 if side == Side.SELL else -1.0
    arr = np.empty(NUM_TOXICITY_FEATURES, dtype=np.float64)
    raw = fv.to_array()
    # Directional flow features aligned with adverse move direction
    for idx in _DIRECTIONAL_INDICES:
        arr[idx] = sign * raw[idx]
    arr[7] = raw[7]  # trade_size_z
    arr[8] = raw[8]  # spread_z
    arr[9] = raw[9]  # vol_ratio
    arr[10] = sign * (raw[10] - raw[11])  # net directional Hawkes excitation
    arr[11] = raw[10] + raw[11]  # total Hawkes activity
    arr[12] = raw[12]  # time_since_trade_s
    arr[13] = raw[13]  # sweep_depth_ticks
    arr[14] = raw[14]  # book_update_rate
    # Active-side recent own markout (negative own markout -> higher toxicity risk)
    arr[15] = raw[15] if side == Side.BUY else raw[16]
    arr[16] = raw[16] if side == Side.BUY else raw[15]
    arr[17] = raw[17]  # vpin benchmark
    arr[18] = 1.0  # explicit bias channel / spare interaction
    return arr


@dataclass(frozen=True, slots=True)
class ToxicityWeights:
    """Serialized pretrained Tier-1 logistic + isotonic weights."""

    version: str
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    iso_x: tuple[float, ...]
    iso_y: tuple[float, ...]
    train_auc_tier1: float = 0.5
    train_auc_tier2: float = 0.5
    val_ece_after: float = 0.0

    def save(self, path: Path) -> None:
        """Write compact canonical JSON weight artifact."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "mean": list(self.mean),
            "scale": list(self.scale),
            "weights": list(self.weights),
            "bias": self.bias,
            "iso_x": list(self.iso_x),
            "iso_y": list(self.iso_y),
            "train_auc_tier1": self.train_auc_tier1,
            "train_auc_tier2": self.train_auc_tier2,
            "val_ece_after": self.val_ece_after,
        }
        path.write_bytes((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    @classmethod
    def load(cls, path: Path) -> ToxicityWeights:
        """Load JSON weights deterministically."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            version=str(raw["version"]),
            mean=tuple(float(v) for v in raw["mean"]),
            scale=tuple(float(v) for v in raw["scale"]),
            weights=tuple(float(v) for v in raw["weights"]),
            bias=float(raw["bias"]),
            iso_x=tuple(float(v) for v in raw["iso_x"]),
            iso_y=tuple(float(v) for v in raw["iso_y"]),
            train_auc_tier1=float(raw.get("train_auc_tier1", 0.5)),
            train_auc_tier2=float(raw.get("train_auc_tier2", 0.5)),
            val_ece_after=float(raw.get("val_ece_after", 0.0)),
        )


def default_tier0_prior_weights() -> ToxicityWeights:
    """Neutral structural prior weights used if no pretrained artifact exists."""
    w = np.zeros(NUM_TOXICITY_FEATURES, dtype=np.float64)
    w[0] = 0.45  # side-aligned OFI
    w[3] = 0.35  # side-aligned short trade imbalance
    w[6] = 0.40  # side-aligned EWMA trade imbalance
    w[9] = 0.25  # vol_ratio
    w[10] = 0.30  # net directional Hawkes
    w[13] = 0.35  # sweep_depth_ticks
    w[15] = -0.35  # negative own recent markout -> higher toxicity
    return ToxicityWeights(
        version="tier0-prior",
        mean=tuple(0.0 for _ in range(NUM_TOXICITY_FEATURES)),
        scale=tuple(1.0 for _ in range(NUM_TOXICITY_FEATURES)),
        weights=tuple(float(x) for x in w),
        bias=-0.65,
        iso_x=(0.0, 1.0),
        iso_y=(0.0, 1.0),
    )


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute unweighted Expected Calibration Error across `[0, 1]` probability bins."""
    n = probs.shape[0]
    if n == 0:
        return 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (probs >= lo) & (probs <= hi) if b == 0 else (probs > lo) & (probs <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(labels[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


@dataclass(frozen=True, slots=True)
class ToxicityPrediction:
    """Calibrated per-side toxicity prediction + diagnostic mode."""

    p_bid: float
    p_ask: float
    tier: str  # "TIER1_ONLINE" | "TIER0_FALLBACK"
    rolling_ece: float


@dataclass(slots=True)
class PendingMaturedSample:
    """Fill waiting for `horizon_ns` maturation before updating calibration or markout."""

    fill_ts_ns: int
    mature_ts_ns: int
    side: Side
    fill_price: float
    mid_at_fill: float
    aligned_x: np.ndarray
    pred_prob: float


def tier0_heuristic_prob(aligned_x: np.ndarray) -> float:
    """Simple monotonic Tier-0 safety heuristic requiring zero learned weights (INV-12)."""
    # Features: 0=ofi, 6=trade_imb_ewma, 9=vol_ratio, 10=net_hawkes, 13=sweep_depth, 15=own_mo
    directional = (
        0.55 * max(0.0, float(aligned_x[0]))
        + 0.55 * max(0.0, float(aligned_x[6]))
        + 0.30 * max(0.0, float(aligned_x[10]))
        + 0.25 * max(0.0, -float(aligned_x[15]))
    )
    stress = 0.15 * min(3.0, max(0.0, float(aligned_x[9]) - 1.0)) + 0.15 * min(
        3.0, max(0.0, float(aligned_x[13]))
    )
    z = -1.15 + directional + stress
    return float(_sigmoid_scalar(z))


class OnlineToxicityEstimator:
    """Tier-1 calibrated logistic toxicity model with delayed maturation & Tier-0 fallback."""

    def __init__(
        self,
        weights: ToxicityWeights | None = None,
        *,
        horizon_ms: int = 1000,
        theta_ticks: float = 0.5,
        tick_size: float = 0.01,
        ece_fallback_threshold: float = 0.22,
        ece_window: int = 64,
        min_ece_samples: int = 25,
        platt_lr: float = 0.015,
        sgd_lr: float = 0.002,
    ) -> None:
        self.artifact = weights or default_tier0_prior_weights()
        self._mean = np.asarray(self.artifact.mean, dtype=np.float64)
        self._scale = np.asarray(self.artifact.scale, dtype=np.float64)
        self._w0 = np.asarray(self.artifact.weights, dtype=np.float64)
        self._w = self._w0.copy()
        self._bias = float(self.artifact.bias)
        self._iso_x = np.asarray(self.artifact.iso_x, dtype=np.float64)
        self._iso_y = np.asarray(self.artifact.iso_y, dtype=np.float64)

        self.horizon_ns = int(horizon_ms) * 1_000_000
        self.theta_ticks = float(theta_ticks)
        self.tick_size = float(tick_size)
        self.ece_threshold = float(ece_fallback_threshold)
        self.min_ece_samples = int(min_ece_samples)
        self.platt_lr = float(platt_lr)
        self.sgd_lr = float(sgd_lr)

        # Online Platt recalibration parameters (clamped against camouflage poisoning)
        self.platt_a: float = 1.0
        self.platt_b: float = 0.0

        self._pending: deque[PendingMaturedSample] = deque(maxlen=512)
        self._hist_p: deque[float] = deque(maxlen=ece_window)
        self._hist_y: deque[float] = deque(maxlen=ece_window)
        self.matured_count: int = 0
        self.fallback_active: bool = False
        self.last_ece: float = 0.0

    def predict_side(self, fv: FeatureVector, side: Side) -> tuple[float, str]:
        """Predict calibrated adverse-selection probability strictly causally from `fv`."""
        x = encode_side_aligned_features(fv, side)
        if self.fallback_active or not np.all(np.isfinite(x)):
            return tier0_heuristic_prob(np.nan_to_num(x, nan=0.0)), "TIER0_FALLBACK"

        raw_logit = _linear_logit_numba(x, self._mean, self._scale, self._w, self._bias)
        if not math.isfinite(raw_logit):
            self.fallback_active = True
            return tier0_heuristic_prob(x), "TIER0_FALLBACK"

        p_uncal = _sigmoid_scalar(raw_logit)
        if self._iso_x.shape[0] >= 2:
            p_iso = float(np.interp(p_uncal, self._iso_x, self._iso_y))
        else:
            p_iso = p_uncal
        p_iso = min(1.0 - 1e-6, max(1e-6, p_iso))
        iso_logit = math.log(p_iso / (1.0 - p_iso))
        p_cal = _sigmoid_scalar(self.platt_a * iso_logit + self.platt_b)
        if not math.isfinite(p_cal):
            self.fallback_active = True
            return tier0_heuristic_prob(x), "TIER0_FALLBACK"
        return float(p_cal), "TIER1_ONLINE"

    def predict(self, fv: FeatureVector) -> ToxicityPrediction:
        """Return calibrated `(p_bid, p_ask)` toxicity estimates and mode status."""
        pb, tier_b = self.predict_side(fv, Side.BUY)
        pa, tier_a = self.predict_side(fv, Side.SELL)
        tier = (
            "TIER0_FALLBACK"
            if (tier_b != "TIER1_ONLINE" or tier_a != "TIER1_ONLINE")
            else "TIER1_ONLINE"
        )
        return ToxicityPrediction(p_bid=pb, p_ask=pa, tier=tier, rolling_ece=self.last_ece)

    def enqueue_fill_for_maturation(
        self,
        *,
        fill_ts_ns: int,
        side: Side,
        fill_price: float,
        mid_at_fill: float,
        quote_features: FeatureVector,
        pred_prob: float,
    ) -> None:
        """Record fill paired with quote-placement features; label matures after `horizon_ns`."""
        self._pending.append(
            PendingMaturedSample(
                fill_ts_ns=fill_ts_ns,
                mature_ts_ns=fill_ts_ns + self.horizon_ns,
                side=side,
                fill_price=fill_price,
                mid_at_fill=mid_at_fill,
                aligned_x=encode_side_aligned_features(quote_features, side),
                pred_prob=pred_prob,
            )
        )

    def poll_matured(self, *, ts_sim_ns: int, current_mid: float) -> list[tuple[Side, float]]:
        """Process samples with `mature_ts_ns <= ts_sim_ns`; return `(side, markout)` pairs."""
        matured_markouts: list[tuple[Side, float]] = []
        thresh = self.theta_ticks * self.tick_size
        while self._pending and self._pending[0].mature_ts_ns <= ts_sim_ns:
            item = self._pending.popleft()
            signed_mo = (
                (current_mid - item.fill_price)
                if item.side == Side.BUY
                else (item.fill_price - current_mid)
            )
            matured_markouts.append((item.side, signed_mo))
            y = 1.0 if signed_mo < -thresh else 0.0

            self._hist_p.append(item.pred_prob)
            self._hist_y.append(y)
            self.matured_count += 1

            # Online bounded Platt recalibration strictly after maturation horizon
            p_clamped = min(1.0 - 1e-6, max(1e-6, item.pred_prob))
            logit = math.log(p_clamped / (1.0 - p_clamped))
            err = p_clamped - y
            self.platt_b = max(-0.5, min(0.5, self.platt_b - self.platt_lr * err))
            self.platt_a = max(0.7, min(1.5, self.platt_a - 0.5 * self.platt_lr * err * logit))

            # Mild L2-anchored SGD update on bounded standardized features
            z = np.clip(
                (item.aligned_x - self._mean) / np.where(self._scale > 1e-9, self._scale, 1.0),
                -5.0,
                5.0,
            )
            self._w = self._w - self.sgd_lr * (err * z + 0.1 * (self._w - self._w0))

            if len(self._hist_p) >= self.min_ece_samples:
                self.last_ece = compute_ece(
                    np.asarray(self._hist_p, dtype=np.float64),
                    np.asarray(self._hist_y, dtype=np.float64),
                )
                self.fallback_active = self.last_ece > self.ece_threshold

        return matured_markouts
