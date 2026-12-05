"""Evaluation suite: metrics, statistics, latency benchmarks, ablation, league, and runner."""

from aegis.eval.ablation import (
    ABLATION_VARIANTS,
    build_ablation_agent,
    compare_ablation_paired,
    execute_parallel_tasks,
)
from aegis.eval.latency_bench import LatencyBenchResult, default_bench_config, run_latency_benchmark
from aegis.eval.league import LeagueStanding, run_league_episode, run_league_suite
from aegis.eval.metrics import EpisodeSummary, GroupSummary, aggregate_episodes
from aegis.eval.stats import (
    PairedComparison,
    holm_bonferroni,
    paired_bootstrap_ci,
    wilcoxon_signed_rank,
)

__all__ = [
    "ABLATION_VARIANTS",
    "EpisodeSummary",
    "GroupSummary",
    "LatencyBenchResult",
    "LeagueStanding",
    "PairedComparison",
    "aggregate_episodes",
    "build_ablation_agent",
    "compare_ablation_paired",
    "default_bench_config",
    "execute_parallel_tasks",
    "holm_bonferroni",
    "paired_bootstrap_ci",
    "run_latency_benchmark",
    "run_league_episode",
    "run_league_suite",
    "wilcoxon_signed_rank",
]
