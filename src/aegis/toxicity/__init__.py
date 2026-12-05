"""Toxicity estimation stack (Tier-1 calibrated online logistic & Tier-0 fallback)."""

from aegis.toxicity.model import (
    NUM_TOXICITY_FEATURES,
    OnlineToxicityEstimator,
    ToxicityPrediction,
    ToxicityWeights,
    compute_ece,
    default_tier0_prior_weights,
    encode_side_aligned_features,
    tier0_heuristic_prob,
)

__all__ = [
    "NUM_TOXICITY_FEATURES",
    "OnlineToxicityEstimator",
    "ToxicityPrediction",
    "ToxicityWeights",
    "compute_ece",
    "default_tier0_prior_weights",
    "encode_side_aligned_features",
    "tier0_heuristic_prob",
]
