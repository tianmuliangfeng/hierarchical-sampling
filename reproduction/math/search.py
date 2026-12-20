"""Small exact counterexample search for hierarchical truncation.

Run python -B run.py. No third-party packages, network or score files.
Tree masks identify labeled leaf sets. Each subtree has its own output law.
"""

from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from functools import cache, lru_cache
from itertools import combinations, combinations_with_replacement, product


@cache
def partitions(mask):
    """Put the lowest bit in the first block and recurse on the complement."""
    if not mask:
        return ((),)
    first = mask & -mask
    rest = mask ^ first
    out = []
    part = rest
    while True:
        out.extend((first | part,) + other for other in partitions(rest ^ part))
        if not part:
            return tuple(out)
        part = (part - 1) & rest


@cache
def trees(mask):
    if mask.bit_count() == 1:
        return ((mask, ()),)
    return tuple((mask, children) for blocks in partitions(mask) if len(blocks) > 1
                 for children in product(*(trees(b) for b in blocks)))


def join(t, u):
    return t[0] | u[0], (t, u)


@lru_cache(maxsize=50000)
def log_interval(x, n):
    """Prove a rational enclosure using x=2**e * u with 1<=u<2."""
    assert x >= 1
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if (1 << e) > x:
        e -= 1
    u = x / (1 << e)
    if x == 2:
        u, e = x, 0
    z = (u - 1) / (u + 1)
    assert 0 <= z <= Q(1, 3)
    term = 2 * z
    value = Q(0)
    for j in range(n):
        value += term / (2*j + 1)
        term *= z*z
    high = value + term / ((2*n + 1)*(1-z*z))
    if e:
        lo2, hi2 = log_interval(Q(2), n)
        value += e*lo2
        high += e*hi2
    return value, high


def compare(lhs, rhs):
    """Sign of a difference between rational linear combinations of logs."""
    coeff = Counter()
    for x, c in lhs:
        coeff[x] += c
    for x, c in rhs:
        coeff[x] -= c
    terms = [(x, c) for x, c in coeff.items() if x != 1 and c]
    if not terms:
        return 0
    for n in (8, 24, 64, 150, 320):
        lower = upper = Q(0)
        for x, c in terms:
            lo, hi = log_interval(x, n)
            lower += c * (lo if c > 0 else hi)
            upper += c * (hi if c > 0 else lo)
        if lower > 0:
            return 1
        if upper < 0:
            return -1
    raise ArithmeticError("Could not certify a strict sign or exact cancellation")


def case(raw, p, stats):
    d, total = len(raw), sum(raw)
    assert tuple(sorted(raw, reverse=True)) == raw and raw[-1] > 0
    w = tuple(Q(x, total) for x in raw)
    k = next(i+1 for i in range(d) if raw[i] >= p*sum(raw[i:]))
    head = frozenset(range(k))
    a, D = w[k-1], sum(w[k:], Q(0))
    assert a > D and (1-p)*a >= p*D
    root = (1 << d) - 1
    leaves = tuple((1 << i, ()) for i in range(d))
    mass = [sum(raw[i] for i in range(d) if mask & (1 << i))
            for mask in range(root+1)]

    @cache
    def laws(tree):
        mask, children = tree
        if not children:
            return frozenset({tuple(Q(mask == (1 << i)) for i in range(d))})
        order = sorted(children, key=lambda c: -mass[c[0]])
        s = 0
        for child in order:
            cutoff = mass[child[0]]
            s += cutoff
            if s*p.denominator >= mass[mask]*p.numerator:
                break
        forced = tuple(c for c in order if mass[c[0]] > cutoff)
        tied = tuple(c for c in order if mass[c[0]] == cutoff)
        count = (s - sum(mass[c[0]] for c in forced)) // cutoff
        outputs = set()
        for selected in combinations(tied, count):
            keep = forced + selected
            for parts in product(*(laws(c) for c in keep)):
                # Retain only paths that remain possible. Child supports are disjoint.
                prob = [Q(0)]*d
                for c, part in zip(keep, parts):
                    q = Q(mass[c[0]], s)
                    for i, value in enumerate(part):
                        if value:
                            assert not prob[i]
                            prob[i] = q*value
                outputs.add(tuple(prob))
        return frozenset(outputs)

    def huffman(queue, prev=0):
        if len(queue) == 1:
            yield queue[0]
            return
        x, y = sorted(mass[t[0]] for t in queue)[:2]
        assert prev <= x
        assert all(not t[1] or mass[t[0]] <= 2*x for t in queue)
        if Q(2, 3) < p < 1 and y >= p*(x+y):
            j = len(queue)-1
            assert y > 2*x and j >= k
            assert x == sum(raw[j:]) and y == raw[j-1]
            assert all(mass[t[0]] == x or not t[1] for t in queue)
        for i, j in combinations(range(len(queue)), 2):
            t, u = queue[i], queue[j]
            if sorted((mass[t[0]], mass[u[0]])) == [x, y]:
                nxt = tuple(c for c in queue if c != t and c != u)
                yield from huffman(nxt + (join(t, u),), y)

    def cost(f):
        return [(v/b, v) for v, b in zip(f, w) if v]

    def support(f):
        return frozenset(i for i, v in enumerate(f) if v)

    universe = set()
    for tree in trees(root):
        outputs = laws(tree)
        stats["tree_instances"] += 1
        stats["tree_instances_with_multiple_tie_outputs"] += len(outputs) > 1
        universe.update(outputs)
    stats["inputs"] += 1
    stats["distinct_laws_summed_over_inputs"] += len(universe)
    assert frozenset().union(*(support(f) for f in universe)) == head
    assert frozenset.intersection(*(support(f) for f in universe)) == frozenset(
        i for i in head if w[i] > 1-p)
    for i in head:
        block = leaves[i]
        for leaf in leaves[i+1:] + leaves[:i][::-1]:
            block = join(block, leaf)
        assert all(f[i] for f in laws(block))
    for f in universe:
        A = support(f)
        assert sum(f) == 1 and all(f[i] >= w[i] for i in A)
        assert sum(abs(v-b) for v, b in zip(f, w))/2 == 1-sum(w[i] for i in A)
    hs = set()
    for tree in huffman(leaves):
        stats["huffman_merge_histories"] += 1
        hs.update(laws(tree))
    stats["inputs_with_multiple_huffman_laws"] += len(hs) > 1
    assert hs and hs <= universe
    if p == 1:
        assert universe == {w}
    if raw == (1, 1, 1) and p == Q(2, 3):
        assert head == {0, 1, 2}
        assert all(len(support(f)) == 2 for f in hs)
        stats["binary_endpoint_obstructions"] += 1
    if not Q(2, 3) < p < 1:
        laws.cache_clear()
        return
    stats["kl_inputs"] += 1
    stats["kl_inputs_no_tail"] += not D
    stats["kl_inputs_single_head"] += k == 1
    stats["kl_inputs_exact_suffix_equality"] += a == p*(a+D)
    expected = {tuple(w[i]+D*(i == r) if i < k else Q(0) for i in range(d))
                for r in head if w[r] == a}
    assert hs == expected
    h = next(iter(hs))
    jh = cost(h)
    assert compare(jh, [(1/p, D/(1-p))]) == (0 if not D or a == p*(a+D) else -1)
    conditional = tuple(v/(1-D) if i < k else Q(0) for i, v in enumerate(w))
    stats["kl_inputs_conditioning_unattainable"] += conditional not in universe
    if d == 4 and k == 3:
        stats["four_leaf_three_head_inputs"] += 1
        flat_stops_early = w[0]+w[1] >= p
        pair_stops_early = w[1] >= p*(w[1]+w[2])
        impossible = conditional not in universe
        assert impossible == (flat_stops_early and pair_stops_early)
        assert impossible == pair_stops_early
        stats["four_leaf_three_head_unattainable"] += impossible
        stats["four_leaf_three_head_pair_equality"] += w[1] == p*(w[1]+w[2])
        stats["four_leaf_three_head_flat_equality"] += w[0]+w[1] == p
        if not flat_stops_early:
            assert laws((root, leaves)) == {conditional}
            stats["four_leaf_three_head_flat_witnesses"] += 1
        if not pair_stops_early:
            grouping = (leaves[0], join(leaves[1], leaves[2]), leaves[3])
            assert laws((root, grouping)) == {conditional}
            stats["four_leaf_three_head_grouped_witnesses"] += 1
    if raw == (81, 81, 9, 1) and p == Q(9, 10):
        assert k == 3 and conditional not in universe
    if raw == (66, 24, 9, 1) and p == Q(9, 10):
        assert conditional in universe
        assert h == (Q(66, 100), Q(24, 100), Q(1, 10), 0)
        assert (Q(11, 15), Q(4, 15), 0, 0) in universe
    for f in universe:
        A = support(f)
        j = cost(f)
        assert compare(j, [(1/(1-D), Q(1))]) == (0 if f == conditional else 1)
        if A == head:
            stats["kl_full_laws"] += 1
            assert compare(j, jh) == (0 if f in hs else -1)
            delta = sum((f[i]-h[i])*w[i] for i in head)
            assert delta == sum((f[i]-w[i])*(w[i]-a) for i in head) >= 0
        else:
            stats["kl_incomplete_laws"] += 1
            assert compare(j, jh) == 1 and 1-sum(w[i] for i in A) >= D+a
            if D:
                # Direct rational enclosures for J*log(1/p) > J_H.
                for terms in (8, 24, 64, 150):
                    lhs = sum(c*log_interval(x, terms)[0] for x,c in j)
                    rhs = sum(c*log_interval(x, terms)[1] for x,c in jh)
                    if lhs*log_interval(1/p, terms)[0] > rhs:
                        break
                else:
                    raise ArithmeticError("Unresolved strict KL margin")
                stats["positive_tail_margin_certified"] += 1
            # A single independent target is held fixed throughout each budget.
            missing = sum(w[i] for i in head - A)
            for m in (1, 3, 10):
                gain = sum(v*((1-x)**m-(1-y)**m) for v,x,y in zip(w,f,h))
                assert gain >= missing - (1-D)*(1-a)**m
                assert all(((1-x)**m > (1-y)**m) == (y > x) for x,y in zip(f,h))
                stats["fixed_target_budget_bounds"] += 1
    laws.cache_clear()


def paired_family(p, k):
    """A separate construction check, without all-tree enumeration."""
    assert k >= 2 and k.bit_count() == 1
    odds = p/(1-p)
    D = 1/(k*odds+1)
    a, b = odds*D, D/k
    assert k*(a+b) == 1
    assert a/(a+D) == p and a/(a+b) > p
    assert all(a < p*(r*a+D) for r in range(2, k+1))
    m = a+b
    while m < 1:
        assert m < p*(2*m)
        m *= 2
    assert m == 1 and a+b == a/(1-D) == Q(1, k)
    jh = [((a+D)/a, a+D)]
    assert compare(jh, [(1/p, D/(1-p))]) == 0
    assert compare(jh, [(1/(1-D), Q(1))]) > 0
    with localcontext() as ctx:
        ctx.prec = 45
        pp = Decimal(p.numerator)/p.denominator
        dd = Decimal(D.numerator)/D.denominator
        bound = -pp.ln()/(1-pp)
        ratio = bound*dd/(-(1-dd).ln())
        return dict(p=str(p), k=k, tail=str(D), ratio=f"{ratio:.12f}", bound=f"{bound:.12f}")


def run():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    counts = [len(trees((1 << d)-1)) for d in range(1, 6)]
    assert counts == [1, 1, 4, 26, 236]
    ps = (Q(11, 20), Q(2, 3), Q(667, 1000), Q(3, 4), Q(4, 5), Q(9, 10), Q(19, 20), Q(1))
    stats = Counter()
    for d in range(1, 6):
        for weights in combinations_with_replacement(range(1, (4 if d == 5 else 7)+1), d):
            for p in ps:
                case(weights[::-1], p, stats)
    supplements = [(66, 24, 9, 1), (81, 81, 9, 1), (9, 9, 1),
                   (18, 18, 1, 1), (10**40, 10**40, 1), (10**40, 10**40, 9, 1)]
    for weights in supplements:
        case(weights, Q(9, 10), stats)
    sharp = [paired_family(p, 2**n) for p in ps[2:-1] for n in (1, 3, 7, 12)]
    result = {"status": "Pass", "thresholds": list(map(str, ps)), "trees_by_d": counts,
              "counts": dict(stats), "extra_weights_at_0.90": supplements,
              "paired_family_separate_checks": sharp}
    return result
