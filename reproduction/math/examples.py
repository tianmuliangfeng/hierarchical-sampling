"""Cross-check the displayed constructions and boundary cases with fractions."""
from collections import Counter
from decimal import localcontext
from fractions import Fraction as Q
from math import prod

from hardness import check_reduction, decode, divergence, hierarchies, huffman, prefix
from search import log_interval
from ternary import binary_comb, enumerate_laws


def direct(tree, raw, p):
    """Compute the local KL sum and probabilities by visiting only surviving paths."""
    def leaves(v):
        if isinstance(v, int):
            return [v]
        return [i for child in v for i in leaves(child)]

    def mass(v):
        return sum(raw[i] for i in leaves(v))

    assert sorted(leaves(tree)) == list(range(len(raw)))
    total = sum(raw)
    path = {}
    bounds = [Q(0), Q(0)]
    visited = 0

    def visit(v, prob, factors):
        nonlocal visited
        if isinstance(v, int):
            assert prob * prod(factors) == Q(raw[v], total)
            path[v] = prob
            return
        assert len(v) >= 2
        kept = sorted(v, key=lambda child: (-mass(child), min(leaves(child))))
        base = retained = mass(v)
        while retained - mass(kept[-1]) >= p * base:
            retained -= mass(kept.pop())
        q = Q(retained, base)
        assert 1 >= q >= p
        if q < 1:
            visited += 1
            for j, value in enumerate(log_interval(1/q, 28)):
                bounds[j] += prob * value
        for child in kept:
            visit(child, prob * Q(mass(child), retained), factors + [q])

    visit(tree, Q(1), [])
    law = tuple(path.get(i, Q(0)) for i in range(len(raw)))
    assert decode(tree, raw, p) == (law, visited)
    assert sum(law) == 1
    assert sum(abs(f - Q(w, total)) for f, w in zip(law, raw))/2 == 1 - Q(sum(raw[i] for i in path), total)
    leaf = [Q(0), Q(0)]
    for i, f in path.items():
        for j, value in enumerate(log_interval(f * total / raw[i], 28)):
            leaf[j] += f * value
    low, high = max(leaf[0], bounds[0]), min(leaf[1], bounds[1])
    assert low <= high and high - low < Q(1, 10**23)
    return law, (low, high)


def table():
    raw, p = (66, 24, 9, 1), Q(9, 10)
    groupings = {
        "pairs": ((0, 1), (2, 3)),
        "huffman": huffman(range(4), raw),
        "contracted": (0, (1, 2, 3)),
        "conditional": ((0, (1, 2)), 3)
    }
    expected = {
        "pairs": ("0.105361", "0.548000", "0.000000"),
        "huffman": ("0.010536", "0.502200", "0.100000"),
        "contracted": ("0.010150", "0.503291", "0.092727"),
        "conditional": ("0.010050", "0.506364", "0.090909")
    }
    rows = {}
    for name, tree in groupings.items():
        f, bounds = direct(tree, raw, p)
        A = sum(q*x for q,x in zip(f,raw))/sum(raw)
        j = Q(divergence(f, raw))
        # The exact interval can be narrower than the rounded decimal sum.
        assert bounds[0]-Q(1,10**82) <= j <= bounds[1]+Q(1,10**82)
        for text, values in zip(expected[name], (bounds, (A,), (f[2],))):
            assert all(abs(x-Q(text)) < Q(1, 2*10**6) for x in values)
        rows[name] = dict(law=list(map(str,f)), agreement=str(A), kl_nats=f"{divergence(f,raw):.16f}")
    return rows


def edge_cases():
    # Conditioning by a ternary root is possible at a rank-one equality.
    w, p = (81, 9, 1), Q(9,10)
    assert prefix(w, p) == 2 and w[0] == p*sum(w[:2])
    goal = ((0,Q(9,10)), (1,Q(1,10)))
    assert (goal, 1) in enumerate_laws(w, p, 3)
    assert all(f != goal for f,_ in enumerate_laws(w, p, 2))
    # A later equality blocks a single cut. Two proportional cuts still work.
    w, p = (24, 18, 6, 1, 1), Q(3,4)
    assert prefix(w, p) == 3 and w[1] == p*sum(w[1:3])
    goal = tuple((i, Q(x,48)) for i,x in enumerate(w[:3]))
    alls = enumerate_laws(w,p,len(w))
    assert (goal,1) not in alls and (goal,2) in alls
    assert (goal,2) in enumerate_laws(w,p,3)
    f,_ = direct(((0,3),(1,2,4)),w,p)
    assert f == (Q(1,2),Q(3,8),Q(1,8),0,0)
    # The equal-head endpoint can have a nonempty tail.
    w,p = (5,5,5,1), Q(11,16)
    k = prefix(w,p)
    assert k == 3 and k+Q(sum(w[k:]),w[k-1]) == 1/(1-p)
    r,_ = direct((0,(1,(2,3))),w,p)
    h,_ = direct(huffman(range(len(w)),w),w,p)
    assert r[0] == 0 and h[0] > 0 and sum((x-y)*z for x,y,z in zip(h,r,w)) == 0
    # A monotone step can violate the all-tree comparison without convexity.
    w,p = (73,10,9,8), Q(9,10)
    g,_ = direct((1,huffman([0,2,3],w)),w,p)
    assert g[0]+g[1] == Q(73,90) < Q(83,100)
    # A high-degree root and an explicit lower-degree representation.
    w,p = (199,)*100+(1,), Q(199,200)
    flat = tuple(range(len(w)))
    small = (binary_comb(tuple(range(99))),99,100)
    f,_ = direct(flat,w,p)
    assert f == direct(small,w,p)[0] == (Q(1,100),)*100+(0,)
    # A height bound attained with three children at every visited split.
    h = 7
    tree, raw = 0, [9**h]
    for depth in range(h):
        mass = sum(raw)
        assert mass % 9 == 0
        tree = tree, len(raw), len(raw)+1
        raw = [2*t for t in raw]+[mass//9]*2
    f,_ = direct(tree,raw,Q(9,10))
    assert f[0] == 1 and Q(raw[0],sum(raw)) == Q(9,10)**h
    return {"single_cut_rank_one_equality": True, "two_cut_later_equality": True,
            "equal_head_endpoint": True, "step_utility_counterexample": True,
            "maximum_root_degree": len(flat), "height_attained": h}


def run():
    # Exercise odd PARTITION totals and a binary input larger than a machine word.
    stats = Counter()
    for tail in ((1,1,1), (1,2,4), (2**90+1, 2**90+3, 2**91+4)):
        scale = 1 if sum(tail)%2 == 0 else 2
        levels, counts = hierarchies(len(tail)+3)
        row = check_reduction(tuple(scale*x for x in tail), Q(3,4), levels, counts)
        assert row["yes_inputs"] == (scale == 1)
        stats.update(row)
    with localcontext() as ctx:
        ctx.prec = 90
        return {"four_constructions": table(), "boundaries": edge_cases(),
                "supplemental_partition": stats}
