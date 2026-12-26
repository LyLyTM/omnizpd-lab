"""Benchmark tables for omnizpd-lab (exact Fraction arithmetic)."""
import sys
from fractions import Fraction as F
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omnizpd.core import (
    assignment_census, bounded_reward_saturation, chain_rewards,
    coverage_value, density_greedy, greedy_marginal, knapsack_optimal,
    noisy_topk_expected, optimal_value, prefill_speedup, query_expected,
    random_expected, synergy_value, threshold_drift, topk_by_score,
)


def fmt(x):
    return f"{float(x):.4f}"


# Canonical store: 12 audio-visual tokens, 8 evidence items.  The most
# relevant evidence (0) is carried by three near-duplicate tokens.
W = [F(x) for x in (8, 7, 6, 5, 4, 3, 2, 1)]
COVERS = [{0}, {0}, {0, 1}, {1}, {2}, {2, 3}, {3}, {4}, {5}, {6}, {7}, {4, 5}]
N = len(COVERS)
FULL = coverage_value(COVERS, W, range(N))


def table1():
    print("== 1. Retained value vs budget k (canonical store, full=36) ==")
    print(" k   opt   greedy  topk-indiv  random   opt/full")
    fn = lambda s: coverage_value(COVERS, W, s)
    for k in range(1, 9):
        opt = optimal_value(fn, N, k)
        greedy = fn(greedy_marginal(fn, N, k))
        scores = [fn({i}) for i in range(N)]
        topk = fn(topk_by_score(scores, k))
        rand = random_expected(COVERS, W, k)
        print(f" {k}  {fmt(opt)}  {fmt(greedy)}   {fmt(topk)}     "
              f"{fmt(rand)}   {fmt(opt / FULL)}")


def table2():
    print("\n== 2. Census over all token->evidence assignments "
          "(8 tokens, 4 evidence, weights 4/3/2/1) ==")
    w = [F(x) for x in (4, 3, 2, 1)]
    for k in (1, 2, 3, 4):
        st = assignment_census(8, 4, w, k)
        print(f" k={k} assignments={st['count']} E[opt]={fmt(st['opt'])} "
              f"E[greedy]={fmt(st['greedy'])} E[topk]={fmt(st['topk'])} "
              f"P(greedy<opt)={fmt(st['greedy_below'])} "
              f"P(topk<opt)={fmt(st['topk_below'])} "
              f"worst greedy/opt={fmt(st['greedy_worst_ratio'])} "
              f"worst topk/opt={fmt(st['topk_worst_ratio'])}")


def table3():
    print("\n== 3. Query conditioning (4 queries, each makes a different "
          "evidence pair critical) ==")
    queries = []
    for hot in range(4):
        w = [F(1)] * 8
        w[2 * hot] = F(10)
        w[2 * hot + 1] = F(9)
        queries.append((w, F(1, 4)))
    for k in (2, 3, 4):
        row = {p: query_expected(COVERS, queries, k, p)
               for p in ("opt", "greedy", "topk_query", "topk_blind", "random")}
        print(f" k={k} " + "  ".join(f"{p}={fmt(v)}" for p, v in row.items()))


def table4():
    print("\n== 4. Sparse final reward vs dense distillation reward "
          "(n=20 tokens, chain of L steps, k kept) ==")
    for L, k in ((3, 4), (4, 4), (5, 5), (4, 8), (6, 6)):
        r = chain_rewards(20, set(range(L)), k)
        f_, d = r["final"], r["distill"]
        print(f" L={L} k={k} subsets={comb(20, k)} "
              f"final: mean={fmt(f_['mean'])} nonzero={fmt(f_['nonzero_fraction'])} "
              f"adv_needed={fmt(f_['advantage'][0])} adv_other={fmt(f_['advantage'][-1])} | "
              f"distill: mean={fmt(d['mean'])} nonzero={fmt(d['nonzero_fraction'])} "
              f"adv_needed={fmt(d['advantage'][0])} adv_other={fmt(d['advantage'][-1])}")


def table5():
    print("\n== 5. Bounded reward min(cap, final + beta*distill), "
          "n=16, L=4, k=5 ==")
    for beta in (F(0), F(1, 4), F(1, 2), F(1), F(2)):
        for cap in (F(1), F(3, 2)):
            r = bounded_reward_saturation(16, set(range(4)), 5, beta, cap)
            print(f" beta={float(beta):.2f} cap={float(cap):.2f} "
                  f"at_cap={fmt(r['at_cap'])} at_max={fmt(r['at_max'])} "
                  f"mean={fmt(r['mean'])}")


def table6():
    print("\n== 6. Prefill speedup vs retention r (cost model) ==")
    for fixed in (F(0), F(1, 10), F(1, 5), F(3, 10)):
        row = "  ".join(f"r={float(r):.2f}:{fmt(prefill_speedup(r, fixed))}x"
                        for r in (F(1, 2), F(1, 5), F(1, 10), F(1, 20)))
        print(f" fixed={float(fixed):.2f}  {row}  "
              f"ceiling={fmt(1 / fixed) if fixed else 'inf'}x")


def table7():
    print("\n== 7. Score noise: selector ranks by individual value + noise "
          "{-d,0,+d} p=(1/4,1/2,1/4), first 9 tokens, k=3 ==")
    covers9 = COVERS[:9]
    fn = lambda s: coverage_value(covers9, W, s)
    print(f" optimal={fmt(optimal_value(fn, 9, 3))} "
          f"greedy={fmt(fn(greedy_marginal(fn, 9, 3)))}")
    for d in (F(0), F(1), F(2), F(4), F(8)):
        v = noisy_topk_expected(covers9, W, 3, d, (F(1, 4), F(1, 2), F(1, 4)))
        print(f" d={float(d):.0f} E[topk noisy]={fmt(v)}")


def table8():
    print("\n== 8. Cross-modal complementarity: audio+visual bonus pairs ==")
    covers = [{0}, {1}, {2}, {3}, {4}, {5}]
    w = [F(x) for x in (2, 2, 5, 5, 4, 4)]  # tokens 0,1 weak alone
    for bonus in (F(0), F(2), F(4), F(8), F(16)):
        bonuses = {(0, 1): bonus}  # ...but complementary together
        fn = lambda s: synergy_value(covers, w, s, bonuses)
        for k in (2, 3):
            opt = optimal_value(fn, 6, k)
            greedy = fn(greedy_marginal(fn, 6, k))
            scores = [fn({i}) for i in range(6)]
            topk = fn(topk_by_score(scores, k))
            print(f" bonus={float(bonus):.0f} k={k} opt={fmt(opt)} "
                  f"greedy={fmt(greedy)} topk={fmt(topk)}")


def table9():
    print("\n== 9. Heterogeneous token cost (audio cheap, visual dear): "
          "count budget vs cost budget ==")
    costs = [1, 1, 3, 1, 3, 3, 1, 3, 1, 1, 1, 3]
    fn = lambda s: coverage_value(COVERS, W, s)
    for budget in (3, 4, 6, 8):
        opt = knapsack_optimal(fn, costs, budget)
        dens = fn(density_greedy(fn, costs, budget))
        print(f" cost_budget={budget} knapsack_opt={fmt(opt)} "
              f"density_greedy={fmt(dens)}")
    for k in (2, 3):
        scores = [fn({i}) for i in range(N)]
        kept = topk_by_score(scores, k)
        print(f" count_budget k={k} topk value={fmt(fn(kept))} "
              f"its cost={sum(costs[i] for i in kept)}")


def table10():
    print("\n== 10. Threshold selector drift (trained at k=3, tau between "
          "3rd/4th score; query score shifts) ==")
    fn = lambda s: coverage_value(COVERS, W, s)
    scores = sorted((fn({i}) for i in range(N)), reverse=True)
    tau = (scores[2] + scores[3]) / 2
    print(f" scores desc={[float(s) for s in scores]} tau={float(tau)}")
    shifts = [(F(-4), F(1, 8)), (F(-2), F(1, 4)), (F(0), F(1, 4)),
              (F(2), F(1, 4)), (F(4), F(1, 8))]
    dist = threshold_drift([fn({i}) for i in range(N)], shifts, tau)
    for kept in sorted(dist):
        print(f" retained={kept} P={fmt(dist[kept])}")
    off = sum(p for kept, p in dist.items() if kept != 3)
    print(f" P(retained != 3) = {fmt(off)}; ratio-conditioned top-k: 0")


if __name__ == "__main__":
    for t in (table1, table2, table3, table4, table5, table6, table7,
              table8, table9, table10):
        t()
