"""Offline leak-free dataset collection, Tier-1 logistic + isotonic fit, and Tier-2 benchmark.

Strictly offline: uses `scikit-learn` (`LogisticRegression`, `IsotonicRegression`,
`HistGradientBoostingClassifier`, `roc_auc_score`, `brier_score_loss`) and asserts
every collected seed lies inside `eval.seeds_train` (`0..999`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from aegis.agents.arena_sim import run_world_episode
from aegis.core.config import AegisConfig, ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.strategy.policy import AegisPolicy, PolicyConfig
from aegis.toxicity.model import (
    OnlineToxicityEstimator,
    ToxicityWeights,
    compute_ece,
    encode_side_aligned_features,
)
from aegis.toxicity.probe import ProbeRecorderAgent

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "configs" / "agents" / "toxicity_weights.json"


@dataclass(frozen=True, slots=True)
class ToxicityTrainMetrics:
    """Offline fit & calibration benchmark metrics comparing Tier 1, Tier 2, and VPIN."""

    n_train: int
    n_cal: int
    n_round2: int
    positive_rate: float
    tier1_auc: float
    tier2_auc: float
    vpin_auc: float
    auc_gap_tier2_minus_tier1: float
    ece_before_cal: float
    ece_after_cal: float
    brier_after_cal: float
    weights_path: str


def _collect_dataset(
    *,
    scenarios: list[ScenarioConfig],
    seeds: list[int],
    cfg: AegisConfig,
    episode_seconds: int,
    prior_weights: ToxicityWeights | None,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for seed in seeds:
        if not cfg.eval.seeds_train.contains(seed):
            raise ValueError(f"Training seed {seed} outside seeds_train={cfg.eval.seeds_train}")
        sc = scenarios[seed % len(scenarios)]
        pol: AegisPolicy | None = None
        if prior_weights is not None:
            tox_est = OnlineToxicityEstimator(
                prior_weights,
                horizon_ms=cfg.agent.toxicity_horizon_ms,
                theta_ticks=cfg.agent.toxicity_theta_ticks,
                tick_size=sc.tick_size,
            )
            pol = AegisPolicy(
                PolicyConfig(
                    mode="GLFT",
                    tick_size=sc.tick_size,
                    lot_size=sc.lot_size,
                    initial_price=sc.initial_price,
                    q_max=cfg.risk.q_max,
                    gamma=0.15,
                    use_toxicity=True,
                    theta_pull=cfg.agent.theta_pull,
                    theta_resume=cfg.agent.theta_resume,
                    toxicity_min_dwell_s=cfg.agent.toxicity_min_dwell_s,
                    size_scaling_beta=cfg.agent.size_scaling_beta,
                    toxicity_theta_ticks=cfg.agent.toxicity_theta_ticks,
                ),
                toxicity_estimator=tox_est,
            )
        probe = ProbeRecorderAgent(
            "subject",
            RngStreams(seed).spawn("probe"),
            tick_size=sc.tick_size,
            policy=pol,
        )
        res = run_world_episode(
            sc, master_seed=seed, subject_agent=probe, episode_seconds=episode_seconds
        )
        thresh = cfg.agent.toxicity_theta_ticks * sc.tick_size
        for rec in res.fill_records:
            pair = probe.quote_features_by_oid.get(rec.fill.client_order_id)
            if pair is None:
                continue
            fv, _ = pair
            xs.append(encode_side_aligned_features(fv, rec.fill.side))
            ys.append(1 if rec.markout_1s < -thresh else 0)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.int64)


def train_and_calibrate(
    *,
    output_path: Path = DEFAULT_WEIGHTS_PATH,
    episode_seconds: int = 45,
    extra_scenarios: list[ScenarioConfig] | None = None,
) -> ToxicityTrainMetrics:
    """Run two-round leak-free training strictly on `seeds_train` and export JSON weights."""
    cfg_raw = yaml.safe_load((REPO_ROOT / "configs" / "quick.yaml").read_text(encoding="utf-8"))
    cfg = AegisConfig.model_validate(cfg_raw)

    scen_names = ("calm", "high_informed", "volatile", "momentum_ignition", "toxicity_camouflage")
    scenarios = [
        ScenarioConfig.model_validate(
            yaml.safe_load(
                (REPO_ROOT / "configs" / "scenarios" / f"{n}.yaml").read_text(encoding="utf-8")
            )
        )
        for n in scen_names
    ]
    if extra_scenarios:
        scenarios.extend(extra_scenarios)

    # Strictly disjoint slices all within seeds_train [0, 999]:
    # [0..49] Round-1 probe | [200..249] Round-2 A3 | [400..449] Train-split cal
    r1_seeds = list(range(0, 50))
    r2_seeds = list(range(200, 250))
    cal_seeds = list(range(400, 450))

    x_r1, y_r1 = _collect_dataset(
        scenarios=scenarios,
        seeds=r1_seeds,
        cfg=cfg,
        episode_seconds=episode_seconds,
        prior_weights=None,
    )

    scaler_r1 = StandardScaler().fit(x_r1)
    clf_r1 = LogisticRegression(C=0.5, max_iter=1000, random_state=42).fit(
        scaler_r1.transform(x_r1), y_r1
    )
    r1_weights = ToxicityWeights(
        version="round1-probe",
        mean=tuple(float(v) for v in scaler_r1.mean_),
        scale=tuple(float(v) for v in scaler_r1.scale_),
        weights=tuple(float(v) for v in clf_r1.coef_[0]),
        bias=float(clf_r1.intercept_[0]),
        iso_x=(0.0, 1.0),
        iso_y=(0.0, 1.0),
    )

    # Round-2 active A3 collection + calibration slice strictly inside seeds_train
    x_r2, y_r2 = _collect_dataset(
        scenarios=scenarios,
        seeds=r2_seeds,
        cfg=cfg,
        episode_seconds=episode_seconds,
        prior_weights=r1_weights,
    )
    x_cal, y_cal = _collect_dataset(
        scenarios=scenarios,
        seeds=cal_seeds,
        cfg=cfg,
        episode_seconds=episode_seconds,
        prior_weights=r1_weights,
    )

    x_comb = np.vstack([x_r1, x_r2])
    y_comb = np.concatenate([y_r1, y_r2])
    scaler = StandardScaler().fit(x_comb)
    x_comb_s = scaler.transform(x_comb)
    x_cal_s = scaler.transform(x_cal)

    clf_t1 = LogisticRegression(C=0.4, max_iter=1000, random_state=42).fit(x_comb_s, y_comb)
    clf_t2 = HistGradientBoostingClassifier(
        max_depth=4, max_iter=120, learning_rate=0.06, random_state=42
    ).fit(x_comb_s, y_comb)

    # VPIN-only benchmark (index 17)
    clf_vpin = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(
        x_comb_s[:, [17]], y_comb
    )

    p_t1_cal = clf_t1.predict_proba(x_cal_s)[:, 1]
    p_t2_cal = clf_t2.predict_proba(x_cal_s)[:, 1]
    p_vpin_cal = clf_vpin.predict_proba(x_cal_s[:, [17]])[:, 1]

    ece_before = compute_ece(p_t1_cal, y_cal.astype(np.float64))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1.0 - 1e-4).fit(
        p_t1_cal, y_cal.astype(np.float64)
    )
    # Fit smooth Platt logistic on logit(p_t1_cal) so extreme toxic tails remain responsive >= 0.65
    p_clip = np.clip(p_t1_cal, 1e-5, 1.0 - 1e-5)
    logits_cal = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    platt_clf = LogisticRegression(C=2.0, max_iter=500, random_state=42).fit(logits_cal, y_cal)

    grid_x = np.linspace(0.0, 1.0, 33)
    grid_clip = np.clip(grid_x, 1e-5, 1.0 - 1e-5)
    grid_logits = np.log(grid_clip / (1.0 - grid_clip)).reshape(-1, 1)
    platt_y = platt_clf.predict_proba(grid_logits)[:, 1]
    iso_y_raw = iso.predict(grid_x)
    # Convex blend preserves isotonic fit in center while keeping extreme tail responsive
    grid_y = 0.50 * iso_y_raw + 0.50 * platt_y
    p_t1_after = np.interp(p_t1_cal, grid_x, grid_y)
    ece_after = compute_ece(p_t1_after, y_cal.astype(np.float64))

    auc_t1 = float(roc_auc_score(y_cal, p_t1_after)) if len(np.unique(y_cal)) > 1 else 0.5
    auc_t2 = float(roc_auc_score(y_cal, p_t2_cal)) if len(np.unique(y_cal)) > 1 else 0.5
    auc_vpin = float(roc_auc_score(y_cal, p_vpin_cal)) if len(np.unique(y_cal)) > 1 else 0.5
    brier_after = float(brier_score_loss(y_cal, p_t1_after))

    final_weights = ToxicityWeights(
        version="tier1-round2-v1",
        mean=tuple(float(v) for v in scaler.mean_),
        scale=tuple(float(v) for v in scaler.scale_),
        weights=tuple(float(v) for v in clf_t1.coef_[0]),
        bias=float(clf_t1.intercept_[0]),
        iso_x=tuple(float(v) for v in grid_x),
        iso_y=tuple(float(v) for v in grid_y),
        train_auc_tier1=round(auc_t1, 6),
        train_auc_tier2=round(auc_t2, 6),
        val_ece_after=round(ece_after, 6),
    )
    final_weights.save(output_path)

    return ToxicityTrainMetrics(
        n_train=int(x_r1.shape[0]),
        n_cal=int(x_cal.shape[0]),
        n_round2=int(x_r2.shape[0]),
        positive_rate=round(float(np.mean(y_cal)), 4),
        tier1_auc=round(auc_t1, 4),
        tier2_auc=round(auc_t2, 4),
        vpin_auc=round(auc_vpin, 4),
        auc_gap_tier2_minus_tier1=round(auc_t2 - auc_t1, 4),
        ece_before_cal=round(ece_before, 4),
        ece_after_cal=round(ece_after, 4),
        brier_after_cal=round(brier_after, 4),
        weights_path=str(output_path),
    )


def main() -> int:
    """CLI entrypoint for `tasks train`."""
    import json
    import sys

    metrics = train_and_calibrate()
    sys.stdout.write(
        json.dumps(
            {
                "n_train": metrics.n_train,
                "n_round2": metrics.n_round2,
                "n_cal": metrics.n_cal,
                "positive_rate": metrics.positive_rate,
                "tier1_auc": metrics.tier1_auc,
                "tier2_auc": metrics.tier2_auc,
                "vpin_auc": metrics.vpin_auc,
                "auc_gap": metrics.auc_gap_tier2_minus_tier1,
                "ece_before": metrics.ece_before_cal,
                "ece_after": metrics.ece_after_cal,
                "brier_after": metrics.brier_after_cal,
                "weights_path": metrics.weights_path,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
