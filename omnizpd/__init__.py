"""omnizpd-lab: exact model of query/budget-conditioned token compression."""
from .core import (
    assignment_census, bounded_reward_saturation, chain_rewards,
    coverage_value, density_greedy, greedy_marginal, knapsack_optimal,
    noisy_topk_expected, optimal_sets, optimal_value, prefill_speedup,
    query_expected, random_expected, synergy_value, threshold_drift,
    threshold_retained, topk_by_score,
)

__all__ = [
    "assignment_census", "bounded_reward_saturation", "chain_rewards",
    "coverage_value", "density_greedy", "greedy_marginal",
    "knapsack_optimal", "noisy_topk_expected", "optimal_sets",
    "optimal_value", "prefill_speedup", "query_expected",
    "random_expected", "synergy_value", "threshold_drift",
    "threshold_retained", "topk_by_score",
]
