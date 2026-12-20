"""Exact, single-process check of the tail-sensitive Huffman utility comparison.

Run with Python 3.10+ without -O. Weights are positive integer units. Multiplying
all normalized output probabilities by their common total avoids an extra scale.
Every comparison, including at a top-p equality, is rational.
"""
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import combinations_with_replacement, product
from math import lcm, prod


@cache
def partitions(leaves):
    """All unordered set partitions, each block sorted by leaf index."""
    if not leaves:
        return ((),)
    first = leaves[:1]
    out = []
    for blocks in partitions(leaves[1:]):
        out.append((first,) + blocks)
        for j, block in enumerate(blocks):
            out.append((first + block,) + blocks[:j] + blocks[j+1:])
    return tuple(out)


@cache
def tree_count(leaves):
    if len(leaves) == 1:
        return 1
    return sum(prod(tree_count(b) for b in blocks)
               for blocks in partitions(leaves) if len(blocks) > 1)


def decode(children, w, p):
    """Recursively decode a particular binary tree, separate from enumeration."""
    if isinstance(children, int):
        return w[children], {children: Q(w[children])}
    (x, left), (y, right) = sorted(
        (decode(c, w, p) for c in children), key=lambda pair: -pair[0])
    if x >= p * (x + y):
        return x + y, {i: f * (x + y) / x for i, f in left.items()}
    return x + y, left | right


def law(tree, w, p):
    _, f = decode(tree, w, p)
    return tuple(f.get(i, 0) for i in range(len(w)))


def huffman(w):
    queue = [(weight, i, i) for i, weight in enumerate(w)]
    while len(queue) > 1:
        queue.sort()
        (a, i, left), (b, j, right) = queue[:2]
        queue[:2] = [(a + b, min(i, j), (left, right))]
    return queue[0][2]


def chain(indices):
    tree = indices[-1]
    for i in reversed(indices[:-1]):
        tree = i, tree
    return tree


def all_laws(w, p):
    """Group identical distributions and retain their tree multiplicities."""
    n = len(w)

    @cache
    def mass(indices):
        return sum(w[i] for i in indices)

    @cache
    def solve(indices):
        if len(indices) == 1:
            i, = indices
            return {((i, Q(w[i])),): 1}
        root = mass(indices)
        target = p * root
        out = Counter()
        for blocks in partitions(indices):
            if len(blocks) == 1:
                continue
            ordered = sorted(blocks, key=lambda b: (-mass(b), b[0]))
            kept, multiplicity = 0, 1
            choices = []
            for block in ordered:
                if kept < target:
                    kept += mass(block)
                    choices.append(solve(block).items())
                else:
                    multiplicity *= tree_count(block)
            for selected in product(*choices):
                pairs = tuple(sorted((i, f * root / kept)
                                     for law_, _ in selected for i, f in law_))
                out[pairs] += multiplicity * prod(count for _, count in selected)
        assert sum(out.values()) == tree_count(indices)
        return out

    out = {}
    for pairs, count in solve(tuple(range(n))).items():
        f = dict(pairs)
        out[tuple(f.get(i, 0) for i in range(n))] = count
    solve.cache_clear()
    mass.cache_clear()
    return out


def cutoff(w, p):
    return next(i+1 for i, x in enumerate(w) if x >= p * sum(w[i:]))


def witness(k, tau, p):
    """One perturbed head per distinct feasible tuple beyond the threshold."""
    kappa = p / (1-p)
    eps = (k + tau - 1 - kappa) / (2*kappa)
    raw = [1 + eps] + [Q(1)] * (k-1) + ([tau] if tau else [])
    scale = lcm(*(x.denominator for x in raw))
    w = tuple(int(x * scale) for x in raw)
    assert cutoff(w, p) == k and Q(sum(w[k:]), w[k-1]) == tau
    h = law(huffman(w), w, p)
    f = law((0, chain(range(1, len(w)))), w, p)
    assert 0 == f[0] < h[0]
    assert sum(x * (y-z) for x, y, z in zip(w, h, f)) > 0


def check(w, p, stats, witnesses):
    d = len(w)
    n = sum(w)
    k = cutoff(w, p)
    a, tail = w[k-1], sum(w[k:])
    tau = Q(tail, a)
    threshold_test = (k + tau) * (1-p)
    scope = threshold_test <= 1
    endpoint = threshold_test == 1
    equal_head = w[0] == a
    kappa = p / (1-p)
    old = (p > 1-Q(1,d) or (p == 1-Q(1,d) and w[0] > w[-1])
           or k < 1 + kappa - 1/kappa)
    assert not old or scope
    if not scope:
        witnesses.add((k, tau, p))
    h = law(huffman(w), w, p)
    r = law(chain(range(d)), w, p)
    laws = all_laws(w, p)
    assert r in laws and h in laws
    assert all(h[:k]) and not any(h[k:])
    assert all(z == x for z, x in zip(h, w) if x > a)
    assert sorted((x, z) for x, z in zip(w, h) if x == a) == sorted(
        (x, x + (tail if i == k-1 else 0)) for i, x in enumerate(w) if x == a)
    if scope:
        if endpoint and equal_head:
            assert r[0] == 0
        else:
            assert r == w[:k-1] + (a+tail,) + (0,) * (d-k)
    # A finite increasing-convex comparison needs only hinges on the score grid.
    # For complete-head laws, step tests suffice for arbitrary increasing utility.
    steps = [tuple(i for i, x in enumerate(w) if x >= t) for t in set(w)]
    hinges = [tuple(max(x-t, 0) for x in w) for t in set(w) | {0}]
    always = set(range(d))
    for f, count in laws.items():
        assert sum(f) == n and not any(f[k:])
        always.intersection_update(i for i, x in enumerate(f) if x)
        diff = tuple(y-z for y, z in zip(f, h))
        full = all(f[:k])
        if full:
            assert all(sum(diff[i] for i in indices) >= 0 for indices in steps)
            stats["full_head_pairs"] += count
        linear = sum(x*dif for x, dif in zip(w, diff))
        if scope:
            assert all(sum(x*dif for x, dif in zip(u, diff)) >= 0 for u in hinges)
            assert (linear == 0) == all(y == x for x, y in zip(w, f) if x > a)
            if not full and not (endpoint and equal_head):
                assert linear > 0
            stats["in_scope_pairs"] += count
            if not old:
                stats["beyond_old_sufficient_conditions"] += count
            if endpoint:
                stats["equal_head_boundary" if equal_head else "unequal_head_boundary"] += count
        elif linear < 0:
            stats["strict_reversal_outside_scope"] += count
        stats["pairs"] += count
    assert always == {i for i, x in enumerate(w) if x > n*(1-p)}
    stats["weight_threshold_cases"] += 1


def main():
    if not __debug__:
        raise RuntimeError("Please enable assertions.")
    ps = [Q(667,1000), Q(11,16), Q(7,10), Q(3,4), Q(19,25),
          Q(4,5), Q(9,10), Q(19,20)]
    stats, witnesses = Counter(), set()
    for d, bound in [(2,8), (3,8), (4,8), (5,6)]:
        assert tree_count(tuple(range(d))) == {2:1, 3:4, 4:26, 5:236}[d]
        for vec in combinations_with_replacement(range(1, bound+1), d):
            for p in ps:
                try:
                    check(vec[::-1], p, stats, witnesses)
                except AssertionError:
                    print(f"Failure for weights {vec[::-1]} at p={p}")
                    raise
    for args in sorted(witnesses):
        witness(*args)
    for item, count in sorted(stats.items()):
        print(item, count)
    print("analytic_witness_instances", len(witnesses))
    print("All checks passed.")


if __name__ == "__main__":
    main()
