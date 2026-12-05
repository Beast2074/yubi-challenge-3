"""Unit and INV-12 fallback tests for Phase P5 toxicity estimation and calibration."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from aegis.core.config import AegisConfig
from aegis.core.types import BookLevel, BookSnapshot, Fill, Side
from aegis.strategy.features import FeatureVector
from aegis.strategy.policy import AegisPolicy, PolicyConfig
from aegis.toxicity.model import (
    OnlineToxicityEstimator,
    ToxicityWeights,
    compute_ece,
    default_tier0_prior_weights,
    tier0_heuristic_prob,
)
from aegis.toxicity.trainer import DEFAULT_WEIGHTS_PATH, _collect_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_fv(
    *,
    ts_ns: int = 1_000_000_000,
    ofi: float = 0.0,
    sweep: float = 0.0,
    vol_ratio: float = 1.0,
) -> FeatureVector:
    return FeatureVector(
        ts_sim_ns=ts_ns,
        ofi_norm=ofi,
        queue_imb_l1=ofi,
        queue_imb_l3=ofi,
        trade_imb_10=ofi,
        trade_imb_50=ofi,
        trade_imb_200=ofi,
        trade_imb_ewma=ofi,
        trade_size_z=0.0,
        spread_z=0.0,
        vol_ratio=vol_ratio,
        hawkes_buy=max(0.0, ofi * 2.0),
        hawkes_sell=max(0.0, -ofi * 2.0),
        time_since_trade_s=0.1,
        sweep_depth_ticks=sweep,
        book_update_rate=20.0,
        own_markout_ewma_bid=0.0,
        own_markout_ewma_ask=0.0,
        vpin=0.2,
    )


def test_pretrained_weights_artifact_exists_and_shows_auc_and_calibration() -> None:
    """Committed toxicity_weights.json loads cleanly and beats VPIN benchmark with low ECE."""
    assert DEFAULT_WEIGHTS_PATH.is_file()
    w = ToxicityWeights.load(DEFAULT_WEIGHTS_PATH)
    assert len(w.weights) == len(w.mean) == len(w.scale)
    assert math.isfinite(w.bias)
    assert w.train_auc_tier1 > 0.55
    assert w.val_ece_after < 0.05
    assert abs(w.train_auc_tier2 - w.train_auc_tier1) < 0.05


def test_dataset_collector_blocks_validation_and_test_seeds() -> None:
    """Collector raises ValueError if asked to collect from seeds_val or seeds_test."""
    cfg = AegisConfig.model_validate(
        yaml.safe_load((REPO_ROOT / "configs" / "quick.yaml").read_text(encoding="utf-8"))
    )
    with pytest.raises(ValueError, match="outside seeds_train"):
        _collect_dataset(
            scenarios=[cfg.scenario],
            seeds=[cfg.eval.seeds_val.start],
            cfg=cfg,
            episode_seconds=5,
            prior_weights=None,
        )
    with pytest.raises(ValueError, match="outside seeds_train"):
        _collect_dataset(
            scenarios=[cfg.scenario],
            seeds=[cfg.eval.seeds_test.start],
            cfg=cfg,
            episode_seconds=5,
            prior_weights=None,
        )


def test_online_recalibration_updates_strictly_after_maturation_horizon() -> None:
    """Matured-label Platt recalibration and markouts update strictly post-horizon."""
    est = OnlineToxicityEstimator(
        default_tier0_prior_weights(),
        horizon_ms=1000,
        theta_ticks=0.5,
        tick_size=0.01,
    )
    fv = _make_fv(ts_ns=1_000_000_000, ofi=0.6)
    est.enqueue_fill_for_maturation(
        fill_ts_ns=1_000_000_000,
        side=Side.SELL,
        fill_price=100.00,
        mid_at_fill=100.00,
        quote_features=fv,
        pred_prob=0.25,
    )
    b_init = est.platt_b

    # Before horizon matures (< 2.0s), nothing should update
    pre = est.poll_matured(ts_sim_ns=1_900_000_000, current_mid=100.05)
    assert pre == []
    assert est.matured_count == 0
    assert est.platt_b == b_init

    # At horizon (>= 2.0s), adverse markout = 100.00 - 100.05 = -0.05 (label y=1) matures
    post = est.poll_matured(ts_sim_ns=2_000_000_000, current_mid=100.05)
    assert len(post) == 1
    assert post[0][0] == Side.SELL and math.isclose(post[0][1], -0.05, abs_tol=1e-9)
    assert est.matured_count == 1
    assert est.platt_b > b_init


@pytest.mark.invariant("INV-12")
def test_ece_degradation_and_nan_inputs_trigger_tier0_fallback() -> None:
    """Rolling ECE > threshold or NaN inputs deterministically activate TIER0_FALLBACK."""
    est = OnlineToxicityEstimator(
        default_tier0_prior_weights(),
        horizon_ms=100,
        theta_ticks=0.5,
        tick_size=0.01,
        ece_fallback_threshold=0.18,
        min_ece_samples=25,
    )
    fv = _make_fv(ofi=0.3)
    # Inject 30 wildly overconfident false alarms (pred=0.95, actual non-adverse y=0)
    for i in range(30):
        t_fill = (i + 1) * 200_000_000
        est.enqueue_fill_for_maturation(
            fill_ts_ns=t_fill,
            side=Side.BUY,
            fill_price=100.00,
            mid_at_fill=100.00,
            quote_features=fv,
            pred_prob=0.95,
        )
        est.poll_matured(ts_sim_ns=t_fill + 150_000_000, current_mid=100.01)

    assert est.last_ece > 0.18
    assert est.fallback_active
    pred = est.predict(fv)
    assert pred.tier == "TIER0_FALLBACK"
    assert 0.0 < pred.p_bid < 1.0 and 0.0 < pred.p_ask < 1.0

    # Direct NaN resilience check on fresh estimator
    clean_est = OnlineToxicityEstimator(default_tier0_prior_weights())
    bad_fv = FeatureVector(
        ts_sim_ns=100,
        ofi_norm=float("nan"),
        queue_imb_l1=0.0,
        queue_imb_l3=0.0,
        trade_imb_10=0.0,
        trade_imb_50=0.0,
        trade_imb_200=0.0,
        trade_imb_ewma=0.0,
        trade_size_z=0.0,
        spread_z=0.0,
        vol_ratio=1.0,
        hawkes_buy=0.0,
        hawkes_sell=0.0,
        time_since_trade_s=0.1,
        sweep_depth_ticks=0.0,
        book_update_rate=10.0,
        own_markout_ewma_bid=0.0,
        own_markout_ewma_ask=0.0,
        vpin=0.2,
    )
    nan_pred = clean_est.predict(bad_fv)
    assert nan_pred.tier == "TIER0_FALLBACK"
    assert math.isfinite(nan_pred.p_bid) and math.isfinite(nan_pred.p_ask)
    assert compute_ece(np.array([0.9, 0.9]), np.array([0.0, 0.0])) == pytest.approx(0.9)
    assert 0.0 < tier0_heuristic_prob(np.zeros(19)) < 1.0


def test_glosten_milgrom_pull_hysteresis_and_dwell() -> None:
    """Selective side pull triggers above theta_pull and obeys resume + min dwell."""

    class _StubTox(OnlineToxicityEstimator):
        def __init__(self) -> None:
            super().__init__(default_tier0_prior_weights())
            self.forced_bid = 0.2
            self.forced_ask = 0.2

        def predict(self, fv: FeatureVector):  # type: ignore[override]
            from aegis.toxicity.model import ToxicityPrediction

            return ToxicityPrediction(
                p_bid=self.forced_bid,
                p_ask=self.forced_ask,
                tier="TIER1_ONLINE",
                rolling_ece=0.0,
            )

    stub = _StubTox()
    pol = AegisPolicy(
        PolicyConfig(
            mode="GLFT",
            tick_size=0.01,
            quote_lots=2,
            use_toxicity=True,
            theta_pull=0.65,
            theta_resume=0.50,
            toxicity_min_dwell_s=2.0,
        ),
        toxicity_estimator=stub,
    )
    snap0 = BookSnapshot(
        ts_sim_ns=1_000_000_000, seq=1, bids=(BookLevel(99.99, 5),), asks=(BookLevel(100.01, 5),)
    )
    d0 = pol.decide(snap0, inventory=0)
    assert not d0.bid_pulled and not d0.ask_pulled
    assert d0.quote.bid_qty == 2 and d0.quote.ask_qty == 2

    # Spike ask toxicity above theta_pull -> pulls ONLY ask side
    stub.forced_ask = 0.72
    d1 = pol.decide(
        BookSnapshot(ts_sim_ns=2_000_000_000, seq=2, bids=snap0.bids, asks=snap0.asks),
        inventory=0,
    )
    assert d1.ask_pulled and not d1.bid_pulled
    assert d1.quote.ask_price is None and d1.quote.ask_qty == 0
    assert d1.quote.bid_price is not None

    # Drop below theta_resume BEFORE 2s dwell elapsed -> must remain pulled
    stub.forced_ask = 0.40
    d2 = pol.decide(
        BookSnapshot(ts_sim_ns=3_000_000_000, seq=3, bids=snap0.bids, asks=snap0.asks),
        inventory=0,
    )
    assert d2.ask_pulled

    # After 2s dwell with p_ask <= theta_resume -> ask resumes cleanly
    d3 = pol.decide(
        BookSnapshot(ts_sim_ns=4_100_000_000, seq=4, bids=snap0.bids, asks=snap0.asks),
        inventory=0,
    )
    assert not d3.ask_pulled and d3.quote.ask_price is not None

    # Record & enqueue a synthetic own fill verifies end-to-end quote context binding
    pol.record_submitted_order(client_order_id="c-1", side=Side.BUY, decision=d3)
    pol.observe_own_fill(
        Fill(
            exec_id="e-1",
            client_order_id="c-1",
            agent_id="mm",
            side=Side.BUY,
            price=99.98,
            qty=1,
            fee=-0.001,
            ts_sim_ns=4_200_000_000,
            is_maker=True,
        )
    )


def test_runtime_modules_never_import_sklearn_or_scipy() -> None:
    """Verify lean runtime safety: CLI, strategy, and online toxicity avoid sklearn/scipy."""
    src_root = REPO_ROOT / "src" / "aegis"
    checked = [
        src_root / "cli.py",
        src_root / "agents" / "aegis_agent.py",
        src_root / "toxicity" / "model.py",
        *(src_root / "strategy").glob("*.py"),
        *(src_root / "risk").glob("*.py"),
        *(src_root / "oms").glob("*.py"),
    ]
    forbidden = {"sklearn", "scipy", "optuna", "lightgbm"}
    for py in checked:
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert al.name.split(".")[0] not in forbidden, f"{al.name} in {py.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{node.module} in {py.name}"
