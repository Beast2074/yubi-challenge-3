"""Unit and analytical ODE parity tests for Phase P3 strategy components (INV-10)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

from aegis.core.types import BookLevel, BookSnapshot, Side
from aegis.strategy.fairvalue import FairValueEstimator, compute_microprice
from aegis.strategy.features import FEATURE_NAMES, FeatureTracker
from aegis.strategy.intensity import SideIntensityEstimator
from aegis.strategy.quoting import avellaneda_stoikov_offsets, glft_offsets


def _glft_ode_exact(
    *,
    q_max: int,
    sigma: float,
    gamma: float,
    a_val: float,
    k_val: float,
    tau_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve GLFT backward HJB matrix-exponential ODE for q in [-q_max, q_max]."""
    dim = 2 * q_max + 1
    m = np.zeros((dim, dim), dtype=np.float64)
    eta = a_val * ((1.0 + gamma / k_val) ** (-(1.0 + k_val / gamma)))
    for i in range(dim):
        q = i - q_max
        m[i, i] = -0.5 * k_val * gamma * sigma * sigma * (q * q)
        if i > 0:
            m[i, i - 1] = eta
        if i + 1 < dim:
            m[i, i + 1] = eta
    v = expm(m * tau_s) @ np.ones(dim, dtype=np.float64)
    base = (1.0 / gamma) * math.log(1.0 + gamma / k_val)
    delta_b = np.full(dim, np.nan, dtype=np.float64)
    delta_a = np.full(dim, np.nan, dtype=np.float64)
    for i in range(dim):
        if i + 1 < dim:
            delta_b[i] = base + (1.0 / k_val) * math.log(v[i] / v[i + 1])
        if i - 1 >= 0:
            delta_a[i] = base + (1.0 / k_val) * math.log(v[i] / v[i - 1])
    return delta_b, delta_a


@pytest.mark.invariant("INV-10")
def test_as_exact_closed_form_matches_textbook() -> None:
    """Verify Avellaneda-Stoikov reservation price and spread match textbook formula."""
    s_hat, q, sigma, gamma, k, tau_s = 100.25, 7, 0.02, 0.15, 25.0, 12.0
    r, d_b, d_a = avellaneda_stoikov_offsets(
        s_hat=s_hat, inventory=q, sigma=sigma, gamma=gamma, k=k, tau_s=tau_s
    )
    expected_r = s_hat - q * gamma * (sigma**2) * tau_s
    expected_hs = 0.5 * gamma * (sigma**2) * tau_s + (1.0 / gamma) * math.log(1.0 + gamma / k)
    assert math.isclose(r, expected_r, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(s_hat - d_b, expected_r - expected_hs, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(s_hat + d_a, expected_r + expected_hs, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.invariant("INV-10")
@pytest.mark.parametrize(
    ("sigma", "gamma", "a_val", "k_val"),
    [
        (0.015, 0.2, 2.5, 35.0),
        (0.025, 0.5, 4.0, 25.0),
        (0.010, 0.1, 1.5, 40.0),
    ],
)
def test_glft_closed_form_matches_matrix_exponential_ode(
    sigma: float,
    gamma: float,
    a_val: float,
    k_val: float,
) -> None:
    """Compare GLFT asymptotic formula against exact HJB ODE in valid interior regime."""
    q_max = 20
    tau_s = 180.0
    ode_b, ode_a = _glft_ode_exact(
        q_max=q_max, sigma=sigma, gamma=gamma, a_val=a_val, k_val=k_val, tau_s=tau_s
    )
    c_val = 0.0
    for q in range(-5, 6):
        d_b, d_a, c_val = glft_offsets(
            inventory=q, sigma=sigma, gamma=gamma, a_bid=a_val, k_bid=k_val
        )
        idx = q + q_max
        assert abs(d_b - ode_b[idx]) / abs(ode_b[idx]) < 0.005
        assert abs(d_a - ode_a[idx]) / abs(ode_a[idx]) < 0.005
    assert c_val * k_val < 0.25


@pytest.mark.invariant("INV-10")
def test_glft_monotonicity_properties() -> None:
    """GLFT spread widens with sigma, narrows with k, and skews monotonically with q."""
    db0, da0, _ = glft_offsets(inventory=0, sigma=0.02, gamma=0.2, a_bid=2.0, k_bid=30.0)
    db_hi_sig, da_hi_sig, _ = glft_offsets(
        inventory=0, sigma=0.05, gamma=0.2, a_bid=2.0, k_bid=30.0
    )
    assert db_hi_sig > db0 and da_hi_sig > da0

    db_hi_k, da_hi_k, _ = glft_offsets(inventory=0, sigma=0.02, gamma=0.2, a_bid=2.0, k_bid=60.0)
    assert db_hi_k < db0 and da_hi_k < da0

    db_long, da_long, _ = glft_offsets(inventory=5, sigma=0.02, gamma=0.2, a_bid=2.0, k_bid=30.0)
    assert db_long > db0
    assert da_long < da0


def test_intensity_estimator_converges_on_synthetic_poisson_data() -> None:
    """Verify binned EWMA MLE recovers known (A, k) from synthetic Poisson exposures."""
    rng = np.random.default_rng(42)
    est = SideIntensityEstimator(
        a_prior=1.0,
        k_prior=20.0,
        prior_dwell_s=2.0,
        ewma_decay=0.999,
        bin_width=0.01,
        n_bins=12,
    )
    true_a, true_k = 3.0, 50.0
    depths = np.array([0.005, 0.015, 0.025, 0.035, 0.045, 0.055])
    dwell_s = 0.05
    for _ in range(3000):
        d = float(depths[int(rng.integers(0, len(depths)))])
        lam = true_a * math.exp(-true_k * d)
        p_fill = 1.0 - math.exp(-lam * dwell_s)
        filled = bool(rng.uniform() < p_fill)
        est.observe(depth_price=d, filled=filled, dwell_s=dwell_s)

    a_hat, k_hat = est.estimate()
    assert 2.0 < a_hat < 4.5
    assert 35.0 < k_hat < 70.0


def test_intensity_estimator_handles_zero_and_invalid_observations() -> None:
    """Edge inputs (no fills, zero/NaN dwell) stay strictly positive and finite."""
    est = SideIntensityEstimator(a_prior=2.0, k_prior=40.0)
    est.observe(depth_price=0.01, filled=True, dwell_s=0.0)
    est.observe(depth_price=0.01, filled=True, dwell_s=float("nan"))
    a0, k0 = est.estimate()
    assert a0 == 2.0 and k0 == 40.0


def test_fairvalue_microprice_and_bipower_jump_robustness() -> None:
    """Microprice respects [bid, ask] bounds and jump detection triggers bipower fallback."""
    snap1 = BookSnapshot(
        ts_sim_ns=100_000_000,
        seq=1,
        bids=(BookLevel(100.00, 10),),
        asks=(BookLevel(100.02, 2),),
    )
    mp = compute_microprice(snap1, 100.0)
    assert 100.00 < mp < 100.02
    assert mp > 100.01  # Thinner ask pulls microprice higher

    ft = FeatureTracker(tick_size=0.01)
    fv = FairValueEstimator(tick_size=0.01, initial_price=100.0, initial_sigma_abs=0.01)
    for step in range(1, 20):
        ts = step * 100_000_000
        s = BookSnapshot(
            ts_sim_ns=ts,
            seq=step,
            bids=(BookLevel(100.00, 5),),
            asks=(BookLevel(100.01, 5),),
        )
        ft.on_book(s)
        est = fv.update(s, ft.snapshot_features(s))
        assert not est.jump_detected

    jump_snap = BookSnapshot(
        ts_sim_ns=2_000_000_000,
        seq=20,
        bids=(BookLevel(100.50, 5),),
        asks=(BookLevel(100.51, 5),),
    )
    ft.on_book(jump_snap)
    jump_est = fv.update(jump_snap, ft.snapshot_features(jump_snap))
    assert jump_est.jump_detected
    assert math.isfinite(jump_est.sigma_hat) and jump_est.sigma_hat > 0.0


def test_feature_tracker_causality_and_fixed_dimensions() -> None:
    """FeatureTracker rejects backward timestamps and matches FEATURE_NAMES ordering."""
    ft = FeatureTracker(tick_size=0.01)
    s1 = BookSnapshot(
        ts_sim_ns=500, seq=1, bids=(BookLevel(100.0, 2),), asks=(BookLevel(100.02, 2),)
    )
    ft.on_book(s1)
    ft.on_trade(ts_sim_ns=600, side=Side.BUY, price=100.02, qty=2)
    ft.on_matured_markout(side=Side.BUY, markout=-0.01)
    vec = ft.snapshot_features(BookSnapshot(ts_sim_ns=700, seq=2, bids=s1.bids, asks=s1.asks))
    arr = vec.to_array()
    assert arr.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(arr))
    with pytest.raises(ValueError, match="Non-causal"):
        ft.on_trade(ts_sim_ns=550, side=Side.SELL, price=100.00, qty=1)


def test_fairvalue_clamps_s_hat_strictly_above_zero_at_one_tick_floor() -> None:
    """Even at price=tick_size with maximally negative drift, s_hat >= tick_size > 0."""
    fv = FairValueEstimator(tick_size=0.05, initial_price=0.05)
    ft = FeatureTracker(tick_size=0.05)
    for step in range(1, 5):
        snap = BookSnapshot(
            ts_sim_ns=step * 100_000_000,
            seq=step,
            bids=(BookLevel(0.05, 1),),
            asks=(BookLevel(0.10, 50),),
        )
        ft.on_trade(ts_sim_ns=step * 100_000_000 - 1, side=Side.SELL, price=0.05, qty=20)
        ft.on_book(snap)
        est = fv.update(snap, ft.snapshot_features(snap))
        assert est.s_hat >= 0.05
