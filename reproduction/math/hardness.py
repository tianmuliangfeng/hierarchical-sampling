"""Finite checks of conditioning hardness and the strict separation constant.

The unified entry point in run.py calls run() with assertions enabled.
"""

from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as F
from heapq import heapify, heappop, heappush
from itertools import combinations_with_replacement, product
from math import lcm, prod


def partitions(mask):
    """Unordered nonempty blocks ordered by their least label."""
    if not mask:
        yield ()
        return
    bit = 1 << (mask.bit_length() - 1)
    for blocks in partitions(mask ^ bit):
        yield blocks + (bit,)
        for j, block in enumerate(blocks):
            yield blocks[:j] + (block | bit,) + blocks[j + 1:]


def hierarchies(d):
    """Give each labeled subtree an index, placing children before parents."""
    ids = {1 << i: [i] for i in range(d)}
    degree = [0] * d
    levels = []
    for mask in range(1, 1 << d):
        if mask in ids:
            continue
        ids[mask] = []
        for blocks in partitions(mask):
            if len(blocks) == 1:
                continue
            options = []
            for children in product(*(ids[b] for b in blocks)):
                arity = max(len(blocks), *(degree[j] for j in children))
                ids[mask].append(len(degree))
                degree.append(arity)
                options.append((children, arity))
            levels.append((mask, blocks, options))
    counts = Counter(degree[j] for j in ids[(1 << d) - 1])
    assert counts[2] == prod(range(1, 2 * d - 2, 2))
    assert sum(counts.values()) == {4: 26, 5: 236, 6: 2752, 7: 39208}[d]
    return levels, counts


def decode(tree, weights, p):
    """Direct sampler for the explicit witnesses, independent of enumeration."""
    def visit(v):
        if isinstance(v, int):
            return weights[v], v, {v: F(1)}, 0
        children = sorted(map(visit, v), key=lambda c: (-c[0], c[1]))
        total = sum(c[0] for c in children)
        kept = 0
        law = {}
        cuts = 0
        for mass, _, sublaw, subcuts in children:
            kept += mass
            cuts += subcuts
            for i, prob in sublaw.items():
                law[i] = mass * prob
            if kept >= p * total:
                break
        return (total, min(c[1] for c in children),
                {i: prob / kept for i, prob in law.items()}, cuts + (kept < total))

    mass, _, law, cuts = visit(tree)
    assert mass == sum(weights) and sum(law.values()) == 1
    return tuple(law.get(i, 0) for i in range(len(weights))), cuts


def huffman(labels, weights):
    heap = [(weights[i], i, i) for i in labels]
    heapify(heap)
    while len(heap) > 1:
        x, i, left = heappop(heap)
        y, j, right = heappop(heap)
        heappush(heap, (x + y, min(i, j), (left, right)))
    return heap[0][2]


def prefix(weights, p):
    remaining = sum(weights)
    for i, x in enumerate(sorted(weights, reverse=True), 1):
        if x >= p * remaining:
            return i
        remaining -= x
    raise AssertionError("The last rank must qualify")


def check_reduction(tail, p, levels, counts):
    n = sum(tail) // 2
    kappa = p / (1 - p)
    c = 3 * kappa * n
    b = kappa * (c + n - F(1, 2))
    a = b + c
    scale = lcm(a.denominator, b.denominator, c.denominator)
    weights = tuple(int(x * scale) for x in (a, b, c, *tail))
    whole = 2 * a + 2 * n
    assert sum(weights) == whole * scale and prefix(weights, p) == 3
    assert c > kappa * sum(tail) and b > c + sum(tail)
    assert b < kappa * (c + sum(tail)) < a
    d = len(weights)
    root = (1 << d) - 1
    mass = [sum(x for i, x in enumerate(weights) if mask >> i & 1)
            for mask in range(root + 1)]
    target = (F(1, 2), b / (2 * a), c / (2 * a)) + (0,) * len(tail)

    # Solve the PARTITION input directly, without consulting any tree.
    halves = [mask for mask in range(1 << len(tail))
              if sum(x for i, x in enumerate(tail) if mask >> i & 1) == n]
    for half in halves:
        left = [j for j in range(3, d) if half >> (j - 3) & 1]
        right = [j for j in range(3, d) if j not in left]
        witness = ((0, huffman(left, weights)), (1, 2, huffman(right, weights)))
        assert decode(witness, weights, p) == (target, 2)

    # Cache output vectors only within a single root partition. Each option
    # still counts once, including different shapes in discarded children.
    laws = [tuple(F(i == j) for i in range(d)) for j in range(d)]
    first = [None] * d
    totals, hits, full = Counter(), Counter(), Counter()
    seen = set()
    stats = Counter()
    for mask, blocks, options in levels:
        ranked = sorted(range(len(blocks)), key=lambda i: -mass[blocks[i]])
        retained = 0
        for stop, j in enumerate(ranked, 1):
            retained += mass[blocks[j]]
            if retained * p.denominator >= mass[mask] * p.numerator:
                break
        keep = ranked[:stop]
        shares = [F(mass[blocks[j]], retained) for j in keep]
        split = (tuple(blocks[j] for j in keep), retained < mass[mask])
        cache = {}
        for children, degree in options:
            if stop == 1:
                j = children[keep[0]]
                law, branch = laws[j], first[j]
            else:
                sublaws = tuple(laws[children[j]] for j in keep)
                if sublaws not in cache:
                    cache[sublaws] = tuple(sum(q * x for q, x in zip(shares, col))
                                            for col in zip(*sublaws))
                law, branch = cache[sublaws], split
            laws.append(law)
            first.append(branch)
            if mask != root:
                continue
            totals[degree] += 1
            if law not in seen:
                assert sum(law) == 1 and not any(law[3:])
                if not halves:
                    assert sum(abs(x - y) for x, y in zip(law, target)) / 2 >= 1 / whole
                seen.add(law)
            if not all(law[:3]):
                continue
            full[degree] += 1
            groups, at_cut = branch
            assert sorted(block & 7 for block in groups) == [1, 6]
            left, right = sorted(groups, key=lambda block: block & 7)
            u = F(mass[left], scale) - a
            t = F(mass[right], scale) - b - c
            assert u.denominator == t.denominator == 1 and u >= 0
            assert t >= n and u + t <= 2 * n
            assert law[0] == (a + u) / (2 * a + u + t)
            if not halves:
                assert t >= n + 1 and F(1, 2) - law[0] >= 1 / whole
            stats["cut_above"] += stop == 1
            stats["cut_at"] += at_cut
            stats["both_cuts"] += stop == 1 and at_cut
            if law == target:
                assert t == u == n and stop > 1 and not at_cut
                hits[degree] += 1
    assert totals == counts and full[2] > 0
    assert bool(sum(hits.values())) == bool(hits[3]) == bool(halves)
    assert hits[2] == 0
    stats.update(inputs=1, yes_inputs=int(bool(halves)), witnesses=len(halves),
                 trees=sum(totals.values()), binary=totals[2], degree_le_3=totals[2] + totals[3],
                 full_head=sum(full.values()), conditioned=sum(hits.values()),
                 conditioned_binary=hits[2], conditioned_degree_le_3=hits[2] + hits[3])
    return stats


def reduction_grid():
    interior, endpoint = Counter(), Counter()
    thresholds = (F(2, 3), F(667, 1000), F(3, 4), F(6, 7), F(9, 10), F(999999, 1000000))
    for r in range(1, 5):
        levels, counts = hierarchies(3 + r)
        for tail in combinations_with_replacement(range(1, 5), r):
            if sum(tail) % 2:
                continue
            for p in thresholds:
                stats = check_reduction(tail, p, levels, counts)
                (endpoint if p == F(2, 3) else interior).update(stats)
    for row in (interior, endpoint):
        assert 0 < row["yes_inputs"] < row["inputs"]
        assert row["both_cuts"] > 0 and row["conditioned"] > 0
    return {"p": list(map(str, thresholds[1:])), "interior": interior, "p=2/3": endpoint}


def binary_trees(mask):
    if mask.bit_count() == 1:
        yield mask.bit_length() - 1
    for blocks in partitions(mask):
        if len(blocks) == 2:
            yield from product(*(binary_trees(b) for b in blocks))


def binary_grid():
    """Test the all-ranks criterion independently of the reduction family."""
    grid, probes = Counter(), Counter()
    for d in range(3, 7):
        trees = list(binary_trees((1 << d) - 1))
        assert len(trees) == prod(range(1, 2 * d - 2, 2))
        for p in (F(667, 1000), F(3, 4), F(4, 5), F(9, 10), F(999999, 1000000)):
            cases = []
            if d <= 5 and p <= F(9, 10):
                cases.extend((grid, xs[::-1]) for xs in combinations_with_replacement(range(1, 8), d))
                if p == F(9, 10):
                    example = {3: (81, 9, 1), 4: (81, 81, 9, 1), 5: (180, 162, 18, 1, 1)}[d]
                    cases.append((grid, example))
            kappa = p / (1 - p)
            for i in range(1, d - 1):
                for delta in (-1, 0, 1):
                    u = kappa * (d - 1 - i) * kappa + F(delta, 10**12)
                    raw = [u] * i + [kappa] * (d - 1 - i) + [1]
                    scale = lcm(u.denominator, kappa.denominator)
                    weights = tuple(int(w * scale) for w in raw)
                    assert prefix(weights, p) == d - 1
                    cases.append((probes, weights))
            for stats, weights in cases:
                k = prefix(weights, p)
                if not 1 < k < d:
                    continue
                target = tuple(F(x, sum(weights[:k])) for x in weights[:k]) + (0,) * (d - k)
                margins = [p * sum(weights[i:k]) - weights[i] for i in range(k - 1)]
                hits = sum(decode(tree, weights, p)[0] == target for tree in trees)
                assert bool(hits) == (min(margins) > 0)
                if hits:
                    witness = (huffman(range(k), weights), huffman(range(k, d), weights))
                    assert decode(witness, weights, p) == (target, 1)
                stats.update(inputs=1, feasible=int(bool(hits)), trees=len(trees),
                             conditioned=hits, equality=int(0 in margins),
                             only_rank_one_fails=int(margins[0] <= 0 and all(x > 0 for x in margins[1:])),
                             later_rank_fails=int(any(x <= 0 for x in margins[1:])))
    for stats in (grid, probes):
        assert stats["feasible"] + stats["only_rank_one_fails"] + stats["later_rank_fails"] == stats["inputs"]
        assert min(stats.values()) > 0
    assert probes["feasible"] == probes["equality"] == 50
    return {"grid": grid, "single_rank_probes": probes}


def decimal(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def divergence(law, weights):
    """Collect equal likelihood ratios before taking high-precision logs."""
    total = sum(weights)
    by_ratio = Counter()
    for q, w in zip(law, weights):
        if q:
            by_ratio[q * total / w] += q
    return sum(decimal(q) * decimal(ratio).ln() for ratio, q in by_ratio.items())


def separation_grid():
    rows = {}
    for p in (F(667, 1000), F(3, 4), F(6, 7), F(9, 10), F(99, 100)):
        kappa = p / (1 - p)
        limit = -1 / decimal(p).ln()
        previous = None
        samples = []
        for n in range(2, 13):
            k = 1 << n
            weights = [k * kappa.numerator] * k + [kappa.denominator] * k
            a = F(weights[0], sum(weights))
            tail = F(sum(weights[k:]), sum(weights))
            assert prefix(weights, p) == k and a == kappa * tail
            assert (1 - a - tail >= p) == (k >= kappa + 2)
            rest = huffman(range(1, k), weights)
            dropped = (0, huffman(range(k, 2 * k), weights))
            law, cuts = decode((rest, dropped), weights, p)
            if k < kappa + 2:
                assert law[0] > 0
                continue
            assert cuts == 1 and law == (0,) + (F(1, k - 1),) * (k - 1) + (0,) * k
            h, hcuts = decode(huffman(range(2 * k), weights), weights, p)
            assert hcuts == 1 and sorted(h) == [0] * k + [a] * (k - 1) + [a + tail]
            cost, base = divergence(law, weights), divergence(h, weights)
            assert abs(cost + decimal(1 - a - tail).ln()) < Decimal("1e-48")
            assert abs(base + decimal(a + tail) * decimal(p).ln()) < Decimal("1e-48")
            ratio = cost / base
            assert ratio > limit and (previous is None or ratio < previous)
            previous = ratio
            samples.append({"k": k, "root_equality": 1 - a - tail == p,
                            "ratio": format(ratio, ".12f")})
        rows[str(p)] = {"limit": format(limit, ".12f"), "samples": samples}
    assert rows["6/7"]["samples"][0]["root_equality"]
    return rows


def boundary_checks():
    weights = [1, 1, 1]
    trees = [(0, 1, 2), (0, (1, 2)), (1, (0, 2)), (2, (0, 1))]
    assert prefix(weights, F(2, 3)) == 3
    for tree in trees:
        law, cuts = decode(tree, weights, F(2, 3))
        assert cuts == 1 and sorted(law) == [0, F(1, 2), F(1, 2)]
        for p in (F(667, 1000), F(1)):
            assert decode(tree, weights, p) == ((F(1, 3),) * 3, 0)
    return {"three_equal_leaves": {"trees": len(trees), "survivors_at_2/3": 2,
                                  "survivors_at_667/1000_and_1": 3}}


def run():
    if not __debug__:
        raise RuntimeError("Enable assertions to run these checks.")
    with localcontext() as ctx:
        ctx.prec = 60
        result = {"boundaries": boundary_checks(), "binary": binary_grid(), "reduction": reduction_grid(),
                  "separation": separation_grid()}
    return result
