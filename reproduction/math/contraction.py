"""Exact checks for the single edge contraction and both additive bounds.

Run python -B run.py. No third-party dependencies or external inputs.
The original all-tree comparison is separate. This check follows every legal
Huffman history on a small grid and decodes both trees from their child lists.
"""
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, combinations_with_replacement
from math import lcm


def integer_weights(w):
    n = lcm(*(v.denominator for v in w))
    out = tuple(int(n*v) for v in w)
    assert sum(out) == n and all(Q(x, n) == v for x, v in zip(out, w))
    return out


def histories(w):
    """For each sequence of tied choices return masses and indexed child lists."""
    def extend(mass, children, active):
        if len(active) == 1:
            yield mass, children
            return
        pair = sorted(mass[i] for i in active)[:2]
        for i, j in combinations(active, 2):
            if sorted((mass[i], mass[j])) == pair:
                left = tuple(t for t in active if t != i and t != j)
                yield from extend(mass+(sum(pair),), children+((i,j),), left+(len(mass),))
    yield from extend(w, ((),)*len(w), tuple(range(len(w))))


def decode(mass, children, d, p):
    """Propagate rational probabilities, checking boundary ties at every split."""
    out = [Q(0)]*d
    cuts = []
    def visit(v, prob):
        if v < d:
            assert not out[v]
            out[v] = prob
            return
        order = sorted(children[v], key=lambda i: -mass[i])
        assert sum(mass[i] for i in order) == mass[v]
        s = 0
        for t, child in enumerate(order):
            s += mass[child]
            if s*p.denominator >= mass[v]*p.numerator:
                break
        if s < mass[v]:
            assert mass[order[t]] > mass[order[t+1]]
            cuts.append((v, order[:t+1], order[t+1:]))
        for i in order[:t+1]:
            visit(i, prob*Q(mass[i],s))
    visit(len(mass)-1, Q(1))
    assert sum(out) == 1
    return tuple(out), cuts


@cache
def series(z, n):
    """Enclose sum z**(2j)/(2j+1) from j=0 to infinity."""
    assert 0 < z < 1
    r = z*z
    term = Q(1)
    value = Q(0)
    for j in range(n):
        value += term/(2*j+1)
        term *= r
    return value, value+term/((2*n+1)*(1-r))


@cache
def slope(t, n=10):
    """Enclose the KL cost per unit of lost mass for relative gain t."""
    z = t/(2+t)
    return tuple((1+z)*s for s in series(z,n))


@cache
def ordered(x, y):
    """Certify the order of two KL slopes, including exact equality."""
    if x == y:
        return 0
    for n in (6, 16, 40, 100):
        a, b = slope(x,n)
        c, d = slope(y,n)
        if b < c:
            return -1
        if a > d:
            return 1
    raise ArithmeticError("Undecided slope comparison")


@cache
def additive_floor(t):
    """A rational lower enclosure for C-1-log(C) with C=phi(t)."""
    lo, hi = slope(t,14)
    z = (hi-1)/(hi+1)
    return lo-1-2*z*series(z,12)[1]


@cache
def envelope(D, u, t):
    """Compare J/D to its factor and J plus log(1-D) to the additive bound."""
    assert ordered(u,t) <= 0
    opt = D/(1-D)
    assert ordered(opt,u) <= 0
    assert D*(slope(u,14)[1]-slope(opt,14)[0]) < additive_floor(t)


def inspect(w, p, counts, *, witness=False, balanced=False):
    assert tuple(sorted(w,reverse=True)) == w and w[-1] > 0
    N, d = sum(w), len(w)
    k = next(i+1 for i in range(d) if w[i] >= p*sum(w[i:]))
    odds = p/(1-p)
    A, T = w[k-1], sum(w[k:])
    D = Q(T,N)
    assert A >= odds*T
    law = tuple(Q(x,N) for x in w)
    conditional = tuple(Q(x,N-T) if i<k else Q(0) for i,x in enumerate(w))
    counts["inputs"] += 1
    counts["zero_tail_inputs"] += k == d
    counts["single_prefix_inputs"] += k == 1
    counts["interior_inputs"] += 1 < k < d
    seen = set()
    for masses, children in histories(w):
        counts["histories"] += 1
        original, cuts = decode(masses,children,d,p)
        if k == d:
            assert not cuts and original == law
            continue
        assert len(cuts) == 1
        v, [r], [tail] = cuts[0]
        assert r < k and w[r] == A and masses[tail] == T
        assert original == tuple(Q(x+(T if i == r else 0),N) if i<k else Q(0)
                                 for i,x in enumerate(w))
        if k == 1:
            assert original == conditional and v == len(masses)-1
            counts["single_prefix_histories_above_second_linear_bound"] += (
                ordered(Q(T,A),1/(2*odds)) > 0)
            continue
        counts["contractions"] += 1
        parent, = (u for u,c in enumerate(children) if v in c)
        sister, = (i for i in children[parent] if i != v)
        B = masses[sister]
        seen.add(B)
        assert B >= A
        assert max(A+T,B) < p*(A+T+B) < A+B
        edited = list(children)
        edited[parent] = (sister,r,tail)
        edited[v] = ()
        improved, newcuts = decode(masses,edited,d,p)
        assert len(newcuts) == 1
        u, kept, dropped = newcuts[0]
        assert u == parent and set(kept) == {sister,r} and dropped == [tail]
        assert all((improved[i]>0) == (i<k) for i in range(d))
        gained = [i for i in range(k) if improved[i] > law[i]]
        assert r in gained and sum(w[i] for i in gained) == A+B
        assert all(improved[i] == law[i]*(Q(A+B+T,A+B) if i in gained else 1)
                   for i in range(k))
        # Read the actual sibling leaf indices off the pre-edit tree. Recover
        # the bridge formula from this set independently of the gain vector.
        def expand(node):
            if node < d:
                yield node
            else:
                for child in children[node]:
                    yield from expand(child)
        siblings = tuple(expand(sister))
        assert sum(w[i] for i in siblings) == B and set(gained) == {r, *siblings}
        difference = sum(v*(f-g) for v,f,g in zip(law,improved,original))
        formula = Q(T, A+B)*sum(law[i]*(law[i]-law[k-1]) for i in siblings)
        assert difference == formula >= 0
        assert (difference > 0) == any(w[i] > A for i in siblings)
        counts["bridge_strict"] += difference > 0
        counts["bridge_tie"] += difference == 0
        counts["bridge_tie_heavier_block"] += difference == 0 and B>A
        if w == (3,3,3,1) and p == Q(3,4):
            assert difference == 0 and B == 6 and w[r] == 3
            counts["three_equal_minima_histories"] += 1
        assert (improved == conditional) == (parent == len(masses)-1)
        assert k != 2 or improved == conditional
        counts["sibling_equal_minimum"] += B == A
        counts["composite_sibling"] += sister >= d
        counts["contractions_at_root"] += parent == len(masses)-1
        counts["contractions_attaining_second_linear_bound"] += A+B == 2*odds*T
        assert (A+B == 2*odds*T) == (B == A == odds*T)
        if balanced:
            assert B == A == odds*T
        if witness:
            assert A == odds*T
            if k == 3:
                assert B == A and parent != len(masses)-1
            else:
                assert k == 2 and improved == conditional
        else:
            assert ordered(Q(T,A+B), Q(T,A)) == -1
            envelope(D,Q(T,A),1/odds)
            envelope(D,Q(T,A+B),1/(2*odds))
    counts["inputs_with_tie_dependent_cost"] += len(seen)>1
    if w == (10,9,9,1) and p == Q(9,10):
        assert seen == {9,19}


def dec(x):
    return Decimal(x.numerator)/x.denominator


def witnesses(p,m,counts):
    """Bound the exact real extremizer and test adjacent rational inputs."""
    odds = p/(1-p)
    t = 1/(m*odds)
    lo, hi = slope(t,75)
    small, large = 1-1/lo, 1-1/hi
    assert 1/(2*(m*odds+1)) < small < large < 1/(2*m*odds+1)
    scale = 10**40
    left = (small*scale).__floor__()
    assert left == (large*scale).__floor__()
    with localcontext() as ctx:
        ctx.prec = 115
        q = dec(1/(1+t))
        C = -q.ln()/(1-q)
        D0 = 1-1/C
        bound = C-1-C.ln()
        for num in (left,left+1):
            D = Q(num,scale)
            a = odds*D
            h = 1-(m*odds+1)*D
            assert Q(1,2)>h>m*a>D and (m==1 or h>a+D)
            for tail in ((D,), (D/2,D/2)):
                w = integer_weights((h,)+(a,)*m+tail)
                inspect(w,p,counts,witness=True)
                # A separate feasible tree that realizes the conditioning lower bound.
                d = len(w)
                masses = list(w)
                children = [()]*d
                def append(block):
                    if len(block)==1:
                        return block[0]
                    masses.append(sum(masses[j] for j in block))
                    children.append(block)
                    return len(masses)-1
                pair = append(tuple(range(1,m+1)))
                tail_id = append(tuple(range(m+1,d)))
                append((0,pair,tail_id))
                out, cuts = decode(masses,children,d,p)
                assert len(cuts) == 1 and cuts[0][2] == [tail_id]
                assert out == tuple(Q(v,sum(w))/(1-D) if i<=m else Q(0)
                                    for i,v in enumerate(w))
            gap = C*dec(D)+(1-dec(D)).ln()
            assert 0 < bound-gap < Decimal("1e-79")
        return dict(p=str(p), j=m, factor=f"{C:.18g}", maximum_nats=f"{bound:.18g}",
                    maximizing_tail=f"{D0:.18g}", heavy=f"{1-dec(m*odds+1)*D0:.18g}",
                    minimum_head=f"{dec(odds)*D0:.18g}")


def balanced_family(p,k,counts):
    odds = p/(1-p)
    D = 1/(k*odds+1)
    a = odds*D
    assert a/(a+D)==p and a/(a+D/k)>p
    assert a+D/k == a/(1-D) == Q(1,k)
    if k in (2,4):
        inspect(integer_weights((a,)*k+(D/k,)*k),p,counts,balanced=True)
    else:
        # All histories induce the same masses. Track the distinguished entry.
        import heapq
        heap = [(a,False)]*k + [(D/k,False)]*k
        heapq.heapify(heap)
        while True:
            x, tag_x = heapq.heappop(heap)
            y, tag_y = heapq.heappop(heap)
            if tag_x or tag_y:
                assert (x,y)==(a,a+D) and tag_y and not tag_x
                break
            heapq.heappush(heap,(x+y,x==D and y==a))
    with localcontext() as ctx:
        ctx.prec=55
        dd = dec(D)
        ratios=[]
        for m in (1,2):
            b = dec(m*a)
            cost = (b+dd)*(1+dd/b).ln()
            ratios.append(f"{cost/(-(1-dd).ln()):.14f}")
        return dict(p=str(p), k=k, ratios=ratios)


def run():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    grid = Counter()
    tied = Counter()
    paired = Counter()
    additive = Counter()
    thresholds = (Q(667,1000),Q(7,10),Q(3,4),Q(4,5),Q(9,10),Q(19,20))
    for d in range(2,7):
        for raw in combinations_with_replacement(range(1,8),d):
            for p in thresholds:
                inspect(raw[::-1],p,grid)
    for w in ((10,9,9,1), (81,81,9,1), (66,24,9,1), (9,1), (9,9,1),
              (50,20,18,1,1), (10**30,10**30,1), (10**30,10**30,9,1)):
        inspect(w,Q(9,10),tied)
    trials = thresholds + (Q(2,3)+Q(1,10**10),1-Q(1,10**10))
    checks = [witnesses(p,m,additive) for p in trials for m in (1,2)]
    limits = [balanced_family(p,k,paired) for p in thresholds for k in (2,4,128,4096)]
    result = dict(status="Pass", grid=grid, supplemental=tied, paired_enumeration=paired,
                  additive_neighbors=additive, additive_witnesses=checks,
                  multiplicative_sequence=limits, thresholds=list(map(str,thresholds)))
    for group in (grid, tied, paired, additive):
        assert group["bridge_tie"] + group["bridge_strict"] == group["contractions"]
    assert grid["three_equal_minima_histories"] == 3
    assert grid["bridge_tie_heavier_block"] > 0 and grid["bridge_strict"] > 0
    return result
