import unittest
from fractions import Fraction as F
from itertools import combinations
from math import comb

from omnizpd.core import (
    assignment_census, bounded_reward_saturation, chain_rewards,
    coverage_value, density_greedy, greedy_marginal, knapsack_optimal,
    noisy_topk_expected, optimal_value, prefill_speedup, query_expected,
    random_expected, synergy_value, threshold_drift, topk_by_score,
)

W = [F(x) for x in (8, 7, 6, 5, 4, 3, 2, 1)]
COVERS = [{0}, {0}, {0, 1}, {1}, {2}, {2, 3}, {3}, {4}, {5}, {6}, {7}, {4, 5}]


class TestCoverage(unittest.TestCase):
    def test_full_value(self):
        self.assertEqual(coverage_value(COVERS, W, range(12)), F(36))

    def test_duplicate_adds_nothing_pure_coverage(self):
        self.assertEqual(coverage_value(COVERS, W, {0, 1}),
                         coverage_value(COVERS, W, {0}))

    def test_second_coverage_bonus(self):
        self.assertEqual(
            coverage_value(COVERS, W, {0, 1}, second=F(1, 2)), F(12))

    def test_topk_trapped_by_duplicates(self):
        fn = lambda s: coverage_value(COVERS, W, s)
        scores = [fn({i}) for i in range(12)]
        self.assertEqual(fn(topk_by_score(scores, 3)), F(26))
        self.assertEqual(optimal_value(fn, 12, 3), F(33))
        self.assertEqual(fn(greedy_marginal(fn, 12, 3)), F(33))

    def test_greedy_optimal_canonical_all_k(self):
        fn = lambda s: coverage_value(COVERS, W, s)
        for k in range(1, 9):
            self.assertEqual(fn(greedy_marginal(fn, 12, k)),
                             optimal_value(fn, 12, k))

    def test_random_expected_matches_brute_force(self):
        for k in (1, 2, 3, 5):
            brute = (sum(coverage_value(COVERS, W, c)
                         for c in combinations(range(12), k))
                     / comb(12, k))
            self.assertEqual(random_expected(COVERS, W, k), brute)

    def test_random_expected_second_matches_brute_force(self):
        k, second = 3, F(1, 3)
        brute = (sum(coverage_value(COVERS, W, c, second)
                     for c in combinations(range(12), k)) / comb(12, k))
        self.assertEqual(random_expected(COVERS, W, k, second), brute)


class TestCensus(unittest.TestCase):
    def test_assignment_census_counts(self):
        st = assignment_census(6, 3, [F(3), F(2), F(1)], 2)
        self.assertEqual(st["count"], 3 ** 6)
        self.assertGreaterEqual(st["opt"], st["greedy"])
        self.assertGreaterEqual(st["greedy"], st["topk"])

    def test_greedy_submodular_guarantee_in_census(self):
        # Coverage is monotone submodular: greedy >= (1 - 1/e) * opt.
        # Exact check with the rational bound 5/8 < 1 - 1/e ~= 0.6321.
        st = assignment_census(7, 4, [F(4), F(3), F(2), F(1)], 3)
        self.assertGreaterEqual(st["greedy_worst_ratio"], F(5, 8))


class TestQueries(unittest.TestCase):
    def setUp(self):
        self.queries = []
        for hot in range(4):
            w = [F(1)] * 8
            w[2 * hot] = F(10)
            w[2 * hot + 1] = F(9)
            self.queries.append((w, F(1, 4)))

    def test_conditioning_beats_blind(self):
        blind = query_expected(COVERS, self.queries, 3, "topk_blind")
        cond = query_expected(COVERS, self.queries, 3, "topk_query")
        greedy = query_expected(COVERS, self.queries, 3, "greedy")
        opt = query_expected(COVERS, self.queries, 3, "opt")
        self.assertLess(blind, cond)
        self.assertLessEqual(cond, greedy)
        self.assertLessEqual(greedy, opt)


class TestChainRewards(unittest.TestCase):
    def test_final_nonzero_fraction_closed_form(self):
        # P(all L needed among k of n) = C(n-L, k-L)/C(n, k)
        r = chain_rewards(20, set(range(4)), 4)
        self.assertEqual(r["final"]["nonzero_fraction"],
                         F(comb(16, 0), comb(20, 4)))
        r = chain_rewards(20, set(range(4)), 8)
        self.assertEqual(r["final"]["nonzero_fraction"],
                         F(comb(16, 4), comb(20, 8)))

    def test_distill_mean_equals_retention(self):
        r = chain_rewards(20, set(range(5)), 5)
        self.assertEqual(r["distill"]["mean"], F(5, 20))

    def test_distill_advantage_uniform_for_needed(self):
        r = chain_rewards(16, set(range(4)), 5)
        adv = r["distill"]["advantage"]
        self.assertEqual(len(set(adv[:4])), 1)
        self.assertGreater(adv[0], 0)
        self.assertLess(adv[-1], 0)

    def test_final_advantage_vanishes_at_k_equals_L_minus_1(self):
        # Budget smaller than the chain: final reward is identically 0,
        # so it carries no learning signal at all; distill still does.
        r = chain_rewards(16, set(range(5)), 4)
        self.assertEqual(r["final"]["mean"], F(0))
        self.assertTrue(all(a == 0 for a in r["final"]["advantage"]))
        self.assertGreater(r["distill"]["advantage"][0], 0)

    def test_chain_rewards_matches_brute_force(self):
        n, needed, k = 10, {0, 1, 2}, 4
        r = chain_rewards(n, needed, k)
        subsets = list(combinations(range(n), k))
        for name, fn in (("final", lambda s: F(1) if needed <= set(s) else F(0)),
                         ("distill", lambda s: F(len(needed & set(s)), 3))):
            vals = [fn(s) for s in subsets]
            self.assertEqual(r[name]["mean"], sum(vals) / len(vals))
            inside = [fn(s) for s in subsets if 0 in s]
            outside = [fn(s) for s in subsets if 0 not in s]
            self.assertEqual(r[name]["advantage"][0],
                             sum(inside) / len(inside)
                             - sum(outside) / len(outside))

    def test_distill_advantage_independent_of_budget(self):
        # (n-L) / (L (n-1)) for every k: dense signal does not dilute
        # as the budget grows, unlike the sparse final reward.
        for k in (2, 4, 8, 12):
            r = chain_rewards(20, set(range(4)), k)
            self.assertEqual(r["distill"]["advantage"][0], F(16, 4 * 19))

    def test_bounded_reward_saturation_grows_with_beta(self):
        lo = bounded_reward_saturation(16, set(range(4)), 5, F(0), F(1))
        hi = bounded_reward_saturation(16, set(range(4)), 5, F(2), F(1))
        self.assertGreater(hi["at_cap"], lo["at_cap"])


class TestCostModel(unittest.TestCase):
    def test_speedup_at_full_retention_is_one(self):
        for fixed in (F(0), F(1, 5), F(1, 2)):
            self.assertEqual(prefill_speedup(F(1), fixed), F(1))

    def test_fixed_overhead_ceiling(self):
        # r -> 0 speedup tends to 1/fixed from below.
        s = prefill_speedup(F(1, 1000), F(1, 5))
        self.assertLess(s, F(5))
        self.assertGreater(s, F(49, 10))

    def test_no_fixed_pure_quadratic(self):
        self.assertEqual(prefill_speedup(F(1, 5), F(0), quadratic=F(1)),
                         F(25))


class TestNoiseAndCosts(unittest.TestCase):
    def test_zero_noise_equals_topk(self):
        covers9 = COVERS[:9]
        fn = lambda s: coverage_value(covers9, W, s)
        scores = [fn({i}) for i in range(9)]
        self.assertEqual(
            noisy_topk_expected(covers9, W, 3, F(0), (F(1, 4), F(1, 2), F(1, 4))),
            fn(topk_by_score(scores, 3)))

    def test_knapsack_beats_density_greedy_somewhere(self):
        costs = [1, 1, 3, 1, 3, 3, 1, 3, 1, 1, 1, 3]
        fn = lambda s: coverage_value(COVERS, W, s)
        for budget in (3, 4, 6, 8):
            self.assertGreaterEqual(knapsack_optimal(fn, costs, budget),
                                    fn(density_greedy(fn, costs, budget)))

    def test_synergy_breaks_greedy(self):
        covers = [{0}, {1}, {2}, {3}, {4}, {5}]
        w = [F(x) for x in (2, 2, 5, 5, 4, 4)]
        bonuses = {(0, 1): F(8)}
        fn = lambda s: synergy_value(covers, w, s, bonuses)
        self.assertEqual(optimal_value(fn, 6, 2), F(12))
        self.assertEqual(fn(greedy_marginal(fn, 6, 2)), F(10))


class TestThreshold(unittest.TestCase):
    def test_threshold_drift_distribution_sums_to_one(self):
        fn = lambda s: coverage_value(COVERS, W, s)
        scores = [fn({i}) for i in range(12)]
        shifts = [(F(-2), F(1, 4)), (F(0), F(1, 2)), (F(2), F(1, 4))]
        dist = threshold_drift(scores, shifts, F(13, 2))
        self.assertEqual(sum(dist.values()), F(1))
        self.assertGreater(len(dist), 1)


if __name__ == "__main__":
    unittest.main()
