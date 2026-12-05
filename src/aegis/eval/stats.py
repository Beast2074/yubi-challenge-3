"""Paired statistical inference (10k bootstrap CIs, Wilcoxon signed-rank, Holm-Bonferroni).

Runtime-safe (pure NumPy + stdlib `math.erfc`; verified against `scipy.stats.wilcoxon`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Paired statistical test comparing treatment `a` vs baseline `b` over identical seeds."""

    label_a: str
    label_b: str
    n_pairs: int
    mean_diff: float
    median_diff: float
    ci_low_95: float
    ci_high_95: float
    wilcoxon_w: float
    p_value_raw: float
    p_value_holm: float

    def to_dict(self) -> dict[str, object]:
        """Serialize to JSON-ready dict."""
        return asdict(self)


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Compute `(mean_diff, median_diff, ci_low_95, ci_high_95)` for `vals_a - vals_b`."""
    arr_a = np.asarray(vals_a, dtype=np.float64)
    arr_b = np.asarray(vals_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.shape[0] == 0:
        raise ValueError("vals_a and vals_b must have equal non-zero length")
    diffs = arr_a - arr_b
    n = diffs.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(np.mean(diffs)), float(np.median(diffs)), float(lo), float(hi)


def _rankdata_average_ties(abs_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute average ranks (1-based) and tie group counts in pure NumPy."""
    n = abs_vals.shape[0]
    order = np.argsort(abs_vals, kind="mergesort")
    sorted_v = abs_vals[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        count = j - i
        if count > 1:
            tie_counts.append(count)
        i = j
    return ranks, np.asarray(tie_counts, dtype=np.float64)


def wilcoxon_signed_rank(vals_a: Sequence[float], vals_b: Sequence[float]) -> tuple[float, float]:
    """Asymptotic tie-corrected two-sided Wilcoxon signed-rank `(W, p_value)` matching SciPy."""
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    nz = diffs[diffs != 0.0]
    n = nz.shape[0]
    if n == 0:
        return 0.0, 1.0
    ranks, ties = _rankdata_average_ties(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    w_stat = min(w_plus, w_minus)

    mean_w = n * (n + 1.0) / 4.0
    tie_adj = float(np.sum(ties**3 - ties)) / 48.0 if ties.size > 0 else 0.0
    var_w = (n * (n + 1.0) * (2.0 * n + 1.0) / 24.0) - tie_adj
    if var_w <= 1e-18:
        return w_stat, 1.0
    z = (w_plus - mean_w) / math.sqrt(var_w)
    p_val = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return w_stat, max(0.0, min(1.0, p_val))


def holm_bonferroni(p_values: Sequence[float]) -> tuple[float, ...]:
    """Step-down Holm-Bonferroni adjusted p-values preserving sorted monotonicity."""
    m = len(p_values)
    if m == 0:
        return ()
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adj = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = p_values[orig_idx] * (m - rank)
        running_max = max(running_max, min(1.0, scaled))
        adj[orig_idx] = running_max
    return tuple(adj)
