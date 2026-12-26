"""Exact (Fraction) model of query/budget-conditioned audio-visual token
compression, inspired by the abstract of OmniZPD (arXiv:2612.36580).

The lab formalises its own small model; it does not reproduce the paper's
experiments.  Tokens cover weighted evidence items (possibly redundantly,
across modalities); a selector keeps k of n tokens under a retention
budget.  All quantities are computed exactly by census over subsets,
queries, score noise, or coverage assignments -- no Monte Carlo.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb

ZERO = F(0)
ONE = F(1)


# ---------------------------------------------------------------- value
def coverage_value(covers, weights, subset, second=ZERO):
    """Weighted evidence covered by `subset`.

    `covers[i]` is the set of evidence items token i carries.  An item
    covered twice adds `second * weight` extra (diminishing redundancy);
    second=0 is pure coverage.
    """
    counts = {}
    for i in subset:
        for e in covers[i]:
            counts[e] = counts.get(e, 0) + 1
    total = ZERO
    for e, c in counts.items():
        total += weights[e]
        if c >= 2:
            total += second * weights[e]
    return total


def synergy_value(covers, weights, subset, bonuses):
    """Coverage value plus pairwise bonuses (cross-modal complementarity:
    an audio token and a visual token that only help together)."""
    s = set(subset)
    total = coverage_value(covers, weights, s)
    for (i, j), b in bonuses.items():
        if i in s and j in s:
            total += b
    return total


def all_subsets(n, k):
    return combinations(range(n), k)


def optimal_value(value_fn, n, k):
    return max(value_fn(c) for c in all_subsets(n, k))


def optimal_sets(value_fn, n, k):
    best = optimal_value(value_fn, n, k)
    return [c for c in all_subsets(n, k) if value_fn(c) == best]


def topk_by_score(scores, k):
    return tuple(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k])


def greedy_marginal(value_fn, n, k):
    chosen = []
    for _ in range(k):
        base = value_fn(chosen)
        nxt = max((i for i in range(n) if i not in chosen),
                  key=lambda i: (value_fn(chosen + [i]) - base, -i))
        chosen.append(nxt)
    return tuple(chosen)


def random_expected(covers, weights, k, second=ZERO):
    """Exact expected coverage of a uniform random k-subset.

    With second=0 each evidence item is covered with hypergeometric
    probability 1 - C(n-c, k)/C(n, k), c = number of tokens carrying it.
    With second>0 the P(count>=2) term is added the same way.
    """
    n = len(covers)
    total = ZERO
    for e, w in enumerate(weights):
        c = sum(1 for cov in covers if e in cov)
        miss = F(comb(n - c, k), comb(n, k)) if n - c >= k else ZERO
        total += w * (ONE - miss)
        if second:
            # P(at least two carriers chosen) = 1 - P(0) - P(1)
            p1 = (F(c * comb(n - c, k - 1), comb(n, k))
                  if k >= 1 and n - c >= k - 1 else ZERO)
            total += second * w * (ONE - miss - p1)
    return total


# ---------------------------------------------------------------- queries
def query_expected(covers, queries, k, policy):
    """Expected retained value over a query distribution.

    `queries` is a list of (weights, probability).  Policies:
      'opt'          per-query optimal subset (oracle selector)
      'greedy'       per-query greedy marginal coverage
      'topk_query'   top-k by per-query individual token value
      'topk_blind'   top-k by query-averaged individual value (one fixed
                     ranking for every query)
      'random'       uniform random k-subset
    """
    n = len(covers)
    if policy == "topk_blind":
        blind = []
        for i in range(n):
            blind.append(sum(p * coverage_value(covers, w, {i})
                             for w, p in queries))
        fixed = topk_by_score(blind, k)
    total = ZERO
    for w, p in queries:
        fn = lambda s, w=w: coverage_value(covers, w, s)
        if policy == "opt":
            v = optimal_value(fn, n, k)
        elif policy == "greedy":
            v = fn(greedy_marginal(fn, n, k))
        elif policy == "topk_query":
            scores = [fn({i}) for i in range(n)]
            v = fn(topk_by_score(scores, k))
        elif policy == "topk_blind":
            v = fn(fixed)
        elif policy == "random":
            v = random_expected(covers, w, k)
        else:
            raise ValueError(policy)
        total += p * v
    return total


# ------------------------------------------------------- reasoning chains
def _overlap_counts(n, L, k):
    """{j: number of k-subsets of n items containing exactly j of L marked}."""
    return {j: comb(L, j) * comb(n - L, k - j)
            for j in range(max(0, k - (n - L)), min(L, k) + 1)}


def chain_rewards(n, needed, k):
    """Census over k-subsets of n tokens for a reasoning chain.

    `needed` is the set of token indices carrying the evidence for the
    L chain steps (one distinct token per step).  Returns dict with,
    for the sparse final-answer reward (1 iff every step's evidence is
    retained) and the dense self-distillation reward (fraction of steps
    whose evidence is retained): mean, variance, fraction of subsets
    with nonzero reward, and per-token advantage
    E[R | token kept] - E[R | token dropped] under uniform k-subsets.
    Computed exactly from hypergeometric overlap counts (identical to
    enumerating every subset; tests cross-check small cases)."""
    needed = set(needed)
    L = len(needed)
    total_subsets = comb(n, k)
    counts = _overlap_counts(n, L, k)

    def reward(name, j):
        return (ONE if j == L else ZERO) if name == "final" else F(j, L)

    def conditional_mean(name, token_needed, kept):
        # Overlap distribution given one specific token is kept/dropped.
        if token_needed and kept:
            sub = _overlap_counts(n - 1, L - 1, k - 1)
            pairs = [(j + 1, c) for j, c in sub.items()]
        elif token_needed:
            sub = _overlap_counts(n - 1, L - 1, k)
            pairs = [(j, c) for j, c in sub.items()]
        elif kept:
            sub = _overlap_counts(n - 1, L, k - 1)
            pairs = [(j, c) for j, c in sub.items()]
        else:
            sub = _overlap_counts(n - 1, L, k)
            pairs = [(j, c) for j, c in sub.items()]
        return (sum(reward(name, j) * c for j, c in pairs)
                / sum(c for _, c in pairs))

    out = {}
    for name in ("final", "distill"):
        mean = sum(reward(name, j) * c for j, c in counts.items()) / total_subsets
        var = (sum((reward(name, j) - mean) ** 2 * c
                   for j, c in counts.items()) / total_subsets)
        adv = []
        for i in range(n):
            adv.append(conditional_mean(name, i in needed, True)
                       - conditional_mean(name, i in needed, False))
        best = max(reward(name, j) for j in counts)
        out[name] = {
            "mean": mean,
            "variance": var,
            "nonzero_fraction": F(
                sum(c for j, c in counts.items() if reward(name, j) > 0),
                total_subsets),
            "advantage": adv,
            "argmax_count": sum(c for j, c in counts.items()
                                if reward(name, j) == best),
        }
    return out


def bounded_reward_saturation(n, needed, k, beta, cap):
    """Fraction of k-subsets whose bounded reward
    min(cap, final + beta * distill) sits at the cap (zero gradient
    signal distinguishing them), and the fraction at the maximum.
    Exact via hypergeometric overlap counts."""
    L = len(set(needed))
    counts = _overlap_counts(n, L, k)
    total = comb(n, k)
    vals = {}
    for j, c in counts.items():
        final = ONE if j == L else ZERO
        v = min(cap, final + beta * F(j, L))
        vals[v] = vals.get(v, 0) + c
    return {
        "at_cap": F(vals.get(cap, 0), total),
        "at_max": F(vals[max(vals)], total),
        "mean": sum(v * c for v, c in vals.items()) / total,
    }


# ------------------------------------------------------------ cost model
def prefill_speedup(retention, fixed=F(0), quadratic=F(1, 2)):
    """Prefill cost model: cost(r) = fixed + (1-fixed) * ((1-q) r + q r^2),
    normalised so cost(1) = 1.  `fixed` is the share of prefill cost that
    token pruning cannot touch (text tokens, selector, embeddings);
    `quadratic` is the attention share of the prunable part.
    Returns speedup 1/cost(r)."""
    r = F(retention)
    cost = fixed + (ONE - fixed) * ((ONE - quadratic) * r + quadratic * r * r)
    return ONE / cost


# ------------------------------------------------------------- score noise
def noisy_topk_expected(covers, weights, k, delta, probs):
    """Exact expected retained value when the selector ranks tokens by
    observed score = individual value + noise, noise in {-delta,0,+delta}
    with probabilities `probs` (a 3-tuple), independent per token.
    Census over all 3^n noise assignments (keep n <= 12), accumulated
    with integer weights over a common denominator."""
    from math import gcd
    n = len(covers)
    base = [coverage_value(covers, weights, {i}) for i in range(n)]
    den = 1
    for p in probs:
        den = den * p.denominator // gcd(den, p.denominator)
    int_probs = [int(p * den) for p in probs]
    subset_value = {}
    total = ZERO
    for noise in product(range(3), repeat=n):
        w_int = 1
        for j in noise:
            w_int *= int_probs[j]
        if w_int == 0:
            continue
        scores = [base[i] + (noise[i] - 1) * delta for i in range(n)]
        kept = topk_by_score(scores, k)
        if kept not in subset_value:
            subset_value[kept] = coverage_value(covers, weights, kept)
        total += w_int * subset_value[kept]
    return total / den ** n


# ------------------------------------------------------- heterogeneous cost
def knapsack_optimal(values_fn, costs, budget):
    """Census optimum of value_fn(subset) subject to total cost <= budget."""
    n = len(costs)
    best = ZERO
    for r in range(n + 1):
        for s in all_subsets(n, r):
            if sum(costs[i] for i in s) <= budget:
                best = max(best, values_fn(s))
    return best


def density_greedy(values_fn, costs, budget):
    """Greedy by marginal value per unit cost, skipping what does not fit."""
    chosen, spent = [], 0
    while True:
        base = values_fn(chosen)
        cands = [i for i in range(len(costs))
                 if i not in chosen and spent + costs[i] <= budget]
        if not cands:
            return tuple(chosen)
        nxt = max(cands, key=lambda i: (
            (values_fn(chosen + [i]) - base) / costs[i], -i))
        if values_fn(chosen + [nxt]) == base:
            return tuple(chosen)
        chosen.append(nxt)
        spent += costs[nxt]


# ------------------------------------------------- coverage-assignment census
def assignment_census(n_tokens, n_evidence, weights, k):
    """Census over every assignment of each token to exactly one evidence
    item (n_evidence ** n_tokens assignments, uniform).  For each, compare
    optimal / greedy / top-k-individual retained value at budget k.
    Returns exact mean values and the fraction of assignments where each
    policy is strictly below optimal, plus the worst greedy/optimal and
    topk/optimal ratios (over assignments with optimal > 0).

    Policy values depend only on the per-evidence token counts, so the
    census caches by count vector (exact same result, far fewer
    evaluations)."""
    stats = {"count": 0, "opt": ZERO, "greedy": ZERO, "topk": ZERO,
             "greedy_below": 0, "topk_below": 0,
             "greedy_worst_ratio": ONE, "topk_worst_ratio": ONE}
    cache = {}
    for assign in product(range(n_evidence), repeat=n_tokens):
        counts = tuple(assign.count(e) for e in range(n_evidence))
        if counts not in cache:
            covers = []
            for e, c in enumerate(counts):
                covers.extend([{e}] * c)
            fn = lambda s: coverage_value(covers, weights, s)
            opt = optimal_value(fn, n_tokens, k)
            greedy = fn(greedy_marginal(fn, n_tokens, k))
            scores = [fn({i}) for i in range(n_tokens)]
            topk = fn(topk_by_score(scores, k))
            cache[counts] = (opt, greedy, topk)
        opt, greedy, topk = cache[counts]
        stats["count"] += 1
        stats["opt"] += opt
        stats["greedy"] += greedy
        stats["topk"] += topk
        stats["greedy_below"] += greedy < opt
        stats["topk_below"] += topk < opt
        if opt > 0:
            stats["greedy_worst_ratio"] = min(stats["greedy_worst_ratio"],
                                              greedy / opt)
            stats["topk_worst_ratio"] = min(stats["topk_worst_ratio"],
                                            topk / opt)
    c = stats["count"]
    for key in ("opt", "greedy", "topk"):
        stats[key] /= c
    stats["greedy_below"] = F(stats["greedy_below"], c)
    stats["topk_below"] = F(stats["topk_below"], c)
    return stats


# ------------------------------------------------------- threshold selector
def threshold_retained(scores, tau):
    return tuple(i for i, s in enumerate(scores) if s >= tau)


def threshold_drift(base_scores, shifts, tau):
    """A selector trained at one retention ratio often ships as a score
    threshold.  `shifts` is a list of (additive score shift, probability)
    across queries/domains; returns the exact distribution of the number
    of retained tokens and P(retained count != target) is left to caller."""
    dist = {}
    for shift, p in shifts:
        kept = len(threshold_retained([s + shift for s in base_scores], tau))
        dist[kept] = dist.get(kept, ZERO) + p
    return dist
