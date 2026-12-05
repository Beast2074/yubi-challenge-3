"""Read-only held-out ID vs OOD toxicity AUC and ECE evaluator cleanly reusing trainer probes."""

from __future__ import annotations

import numpy as np

from aegis.agents.aegis_agent import DEFAULT_TOXICITY_WEIGHTS_PATH
from aegis.agents.arena_sim import run_world_episode
from aegis.core.config import AegisConfig, ScenarioConfig
from aegis.core.rng import RngStreams
from aegis.strategy.policy import AegisPolicy, PolicyConfig
from aegis.toxicity.model import (
    OnlineToxicityEstimator,
    ToxicityWeights,
    compute_ece,
)
from aegis.toxicity.probe import ProbeRecorderAgent


def roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact Mann-Whitney U ROC-AUC cleanly in pure NumPy."""
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    sorted_s = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum = float(np.sum(ranks[y_true == 1]))
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _eval_tox_on_scenarios(
    cfg: AegisConfig,
    weights: ToxicityWeights,
    scenarios: list[ScenarioConfig],
    seeds: list[int],
    *,
    episode_seconds: int,
) -> tuple[float, float, int, float]:
    probs: list[float] = []
    ys: list[int] = []
    for s in seeds:
        for sc in scenarios:
            tox_est = OnlineToxicityEstimator(
                weights,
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
                RngStreams(s).spawn(f"toxeval:{sc.name}"),
                tick_size=sc.tick_size,
                policy=pol,
            )
            res = run_world_episode(
                sc, master_seed=s, subject_agent=probe, episode_seconds=episode_seconds
            )
            thresh = cfg.agent.toxicity_theta_ticks * sc.tick_size
            for rec in res.fill_records:
                pair = probe.quote_features_by_oid.get(rec.fill.client_order_id)
                if pair is None:
                    continue
                fv, _ = pair
                prob, _ = tox_est.predict_side(fv, rec.fill.side)
                probs.append(prob)
                ys.append(1 if rec.markout_1s < -thresh else 0)
    if not probs:
        return 0.5, 0.0, 0, 0.0
    p_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.int64)
    return (
        round(roc_auc_numpy(y_arr, p_arr), 4),
        round(compute_ece(p_arr, y_arr.astype(np.float64)), 4),
        len(probs),
        round(float(np.mean(y_arr)), 4),
    )


def evaluate_toxicity_splits(
    cfg: AegisConfig,
    scenarios: list[ScenarioConfig],
    *,
    seeds: list[int],
    episode_seconds: int = 120,
) -> dict[str, object]:
    """Evaluate frozen Tier-1 weights on held-out ID vs OOD scenarios (read-only)."""
    weights = ToxicityWeights.load(DEFAULT_TOXICITY_WEIGHTS_PATH)
    id_scs = [s for s in scenarios if s.name != "ood_stress"]
    ood_scs = [s for s in scenarios if s.name == "ood_stress"]
    id_auc, id_ece, id_n, id_pos = _eval_tox_on_scenarios(
        cfg, weights, id_scs, seeds[:8], episode_seconds=episode_seconds
    )
    ood_auc, ood_ece, ood_n, ood_pos = _eval_tox_on_scenarios(
        cfg, weights, ood_scs, seeds[:15], episode_seconds=episode_seconds
    )
    return {
        "weights_version": weights.version,
        "test_id_auc": id_auc,
        "test_id_ece": id_ece,
        "test_id_n": id_n,
        "test_id_pos_rate": id_pos,
        "test_ood_auc": ood_auc,
        "test_ood_ece": ood_ece,
        "test_ood_n": ood_n,
        "test_ood_pos_rate": ood_pos,
    }
