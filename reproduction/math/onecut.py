"""Check conditioning with one reached pruning vertex, using exact decisions."""
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import combinations, combinations_with_replacement
from math import lcm


def insert(node, label):
    """Add the largest label. Deletion and unary contraction undo one insertion."""
    yield (node, label)
    if isinstance(node, tuple):
        yield node + (label,)
        for i, c in enumerate(node):
            for new in insert(c, label):
                yield node[:i]+(new,)+node[i+1:]


@cache
def trees(d):
    if d == 1:
        return (0,)
    return tuple(t for base in trees(d-1) for t in insert(base,d-1))


def integers(w):
    n = lcm(*(v.denominator for v in w))
    out = tuple(int(v*n) for v in w)
    assert all(Q(i,n)==v for i,v in zip(out,w))
    return out


def rank(raw,p):
    return next(i+1 for i,v in enumerate(raw) if v>=p*sum(raw[i:]))


def bundle(entries):
    return entries[0] if len(entries)==1 else tuple(entries)


def leaf_set(node):
    if isinstance(node,int):
        return {node}
    return set().union(*(leaf_set(c) for c in node))


def case(raw,p,counts,by_size):
    d = len(raw)
    k = rank(raw,p)
    assert 1<k<d and tuple(sorted(raw, reverse=True))==raw and raw[-1]>0
    a = raw[k-1]
    tail = sum(raw[k:])
    assert a>tail
    counts["inputs"] += 1
    counts["tree_instances"] += len(trees(d))
    by_size[f"d{d}_k{k}"] += 1
    @cache
    def mass(t):
        return raw[t] if isinstance(t,int) else sum(map(mass,t))
    @cache
    def head(t):
        if isinstance(t,int):
            return raw[t] if t<k else 0
        return sum(map(head,t))

    def options(t):
        """All eligible retained sets, allowing every local order of equal masses."""
        s = 0
        for child in sorted(t,key=mass,reverse=True):
            r = mass(child)
            s += r
            if s*p.denominator >= mass(t)*p.numerator:
                break
        forced = tuple(c for c in t if mass(c)>r)
        tied = tuple(c for c in t if mass(c)==r)
        n = (s-sum(map(mass,forced)))//r
        return s, tuple(forced+group for group in combinations(tied,n))

    @cache
    def exact(t):
        """Return the number of reached cuts or None if conditioning is impossible."""
        H = head(t)
        if not H:
            return None
        if isinstance(t,int):
            return 0
        s, choices = options(t)
        for keep in choices:
            cuts = int(s<mass(t))
            for c in keep:
                # Local transition must equal the conditional mass of this child.
                if mass(c)*H != head(c)*s:
                    break
                n = exact(c)
                if n is None:
                    break
                cuts += n
            else:
                assert len(choices)==1
                assert cuts>0 or mass(t)==H
                return cuts
        return None

    def first_branch(tree,bad):
        """Follow actually retained children and inspect the first branching."""
        v = tree
        H = sum(raw[:k])
        while True:
            assert head(v)==H
            kept = []
            s = 0
            for c in sorted(v,key=mass,reverse=True):
                kept.append(c)
                s += mass(c)
                if s*p.denominator >= mass(v)*p.numerator:
                    break
            if len(kept)>1:
                break
            v, = kept
        counts["conditioning_trees"] += 1
        counts["first_branch_below_root"] += v!=tree
        assert sum(head(c) for c in kept)==H
        assert all(head(c)*s==mass(c)*H for c in kept)
        if s==H:
            assert not bad
            assert (s-mass(kept[-1]))*p.denominator < mass(v)*p.numerator
            assert s>=p*sum(raw) and mass(kept[-1])>tail
            root = tuple(kept)+(bundle(tuple(range(k,d))),)
            assert exact(root)==1
            counts["unit_fractions_reattached"] += 1
            return
        assert 0<H<s
        counts["nontrivial_equal_fractions"] += 1
        for left,right in combinations(kept,2):
            L,R = leaf_set(left),leaf_set(right)
            prefix = set(range(k))
            U,X,V,Y = L & prefix,L-prefix,R & prefix,R-prefix
            assert U and V and X and Y
            assert len(U|V|X|Y)==len(U)+len(V)+len(X)+len(Y)
            # Check the nonzero polynomial by expanding its signed monomials.
            plus = {(i,j) for i in U for j in Y}
            minus = {(i,j) for i in V for j in X}
            assert plus and minus and not (plus & minus)
            assert sum(raw[i]*raw[j] for i,j in plus)==sum(raw[i]*raw[j] for i,j in minus)
            counts["quadratic_pairs_checked"] += 1
        if bad:
            counts["exceptions_with_quadratic"] += 1
            counts["exceptions_below_root"] += v!=tree

    bad = [i for i in range(1,k-1) if raw[i]>=p*sum(raw[i:k])]
    histogram = Counter()
    for tree in trees(d):
        n = exact(tree)
        if n is not None:
            histogram[n] += 1
            first_branch(tree,bad)
    assert all(0<c<=d-k for c in histogram)
    feasible = 1 in histogram
    assert feasible == (not bad)
    counts["one_cut_feasible"] += feasible
    counts["conditioning_feasible"] += bool(histogram)
    counts["conditioning_needs_multiple_cuts"] += bool(histogram) and not feasible
    counts["one_tail_inputs"] += d==k+1
    counts["one_tail_obstructions"] += d==k+1 and not feasible
    counts["nonfinal_internal_obstruction"] += any(i<k-2 for i in bad)
    counts["multiple_failed_tests"] += len(bad)>1
    counts["internal_equality"] += any(raw[i]==p*sum(raw[i:k]) for i in bad)
    counts["strict_original_suffix"] += raw[k-1]>p*sum(raw[k-1:])
    if d==k+1:
        assert bool(histogram)==feasible
    if d==4:
        assert bool(histogram)==(k!=3 or raw[1]<p*(raw[1]+raw[2]))

    def huffman(entries):
        if len(entries)==1:
            yield entries[0]
            return
        pair = sorted(map(mass,entries))[:2]
        for i,j in combinations(range(len(entries)),2):
            x,y = entries[i],entries[j]
            if sorted((mass(x),mass(y)))==pair:
                rest = tuple(t for l,t in enumerate(entries) if l not in (i,j))
                yield from huffman(rest+((x,y),))

    def direct(tree):
        """Decode the witnesses top down with rational arithmetic."""
        law = [Q(0)]*d
        stack = [(tree,Q(1))]
        cuts = 0
        while stack:
            node,prob = stack.pop()
            if isinstance(node,int):
                law[node] = prob
                continue
            s, choices = options(node)
            assert len(choices)==1
            cuts += s<mass(node)
            for c in choices[0]:
                stack.append((c,prob*Q(mass(c),s)))
        assert law==[Q(v,sum(raw[:k])) if i<k else Q(0) for i,v in enumerate(raw)]
        return cuts

    if feasible:
        first = raw[0]>=p*sum(raw[:k])
        counts["isolate_first"] += first
        counts["keep_prefix_block"] += not first
        counts["first_equality"] += raw[0]==p*sum(raw[:k])
        block = tuple(range(int(first),k))
        for subtree in huffman(block):
            root = ((0,) if first else ())+ (subtree,bundle(tuple(range(k,d))))
            assert exact(root)==direct(root)==1
            counts["constructive_histories"] += 1
    if d==5 and k==3 and raw[0]==raw[1]+raw[2] and raw[3]==raw[4] and bad:
        witness = ((0,3),(1,2,4))
        if raw[1]<p*sum(raw[1:4]):
            assert exact(witness)==direct(witness)==2 and 2 in histogram
    if raw==(132,75,24,4,3) and p==Q(3,4):
        assert bad and exact(((0,3),(1,2,4)))==direct(((0,3),(1,2,4)))==2
    if raw==(270,243,27,1,1,1) and p==Q(9,10):
        witness = (((0,3),(1,2,4)),5)
        assert bad and exact(witness)==direct(witness)==3
    mass.cache_clear()
    head.cache_clear()
    exact.cache_clear()
    return histogram


def splits(n):
    for s in sorted({(1,)*n, tuple(range(n,0,-1)), tuple(2**j for j in reversed(range(n))),
                     (100,)+(1,)*(n-1)}):
        if n==1 and s!=(1,):
            continue
        yield tuple(Q(x,sum(s)) for x in s)


def run():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    sizes = [len(trees(d)) for d in range(1,7)]
    assert sizes==[1,1,4,26,236,2752]
    assert all(len(trees(d))==len(set(trees(d))) for d in range(1,7))
    grid, targeted, counterexamples = Counter(), Counter(), Counter()
    by_size = Counter()
    ps = (Q(667,1000), Q(3,4), Q(9,10), 1-Q(1,10**6))
    for d in range(3,7):
        for w in combinations_with_replacement(range(1,8),d):
            for p in ps[:3]:
                if 1<rank(w[::-1],p)<d:
                    case(w[::-1],p,grid,by_size)
    for p in ps:
        odds = p/(1-p)
        for d in range(3,7):
            for k in range(2,d):
                for tail in splits(d-k):
                    for j in range(1,k):
                        for delta in (Q(-1,10**12),Q(0),Q(1,10**12)):
                            low = (odds,)*(k-j)
                            v = odds*sum(low)+delta
                            w = integers((v,)*j+low+tail)
                            assert rank(w,p)==k
                            case(w,p,targeted,by_size)
                            if 2<=j<k-1:
                                targeted["nonfinal_internal_threshold_probes"] += 1
                    if k>=4:
                        prefix = [odds]
                        for i in range(k-1):
                            prefix.insert(0,odds*sum(prefix))
                        case(integers(tuple(prefix)+tail),p,targeted,by_size)
    examples = []
    for p in ps:
        odds = p/(1-p)
        for delta in (0,1):
            a = 2*odds
            b = odds*a+delta
            w = integers((b+a,b,a,1,1))
            histogram = case(w,p,counterexamples,by_size)
            assert 1 not in histogram and 2 in histogram
            examples.append(dict(p=str(p),raw=w,strict=bool(delta),
                                 conditioning_trees_by_cuts=dict(histogram)))
    extra = Counter()
    extra_examples = []
    for p,w in ((Q(3,4),(132,75,24,4,3)),(Q(9,10),(270,243,27,1,1,1))):
        histogram = case(w,p,extra,Counter())
        assert histogram and 1 not in histogram
        extra_examples.append(dict(p=str(p),raw=w,conditioning_trees_by_cuts=dict(histogram)))
    assert extra["exceptions_below_root"]>0
    assert extra["exceptions_with_quadratic"]==extra["conditioning_trees"]
    for group in (grid,targeted,counterexamples,extra):
        assert group["conditioning_trees"]==group["unit_fractions_reattached"]+group["nontrivial_equal_fractions"]
    result = dict(status="Pass",trees_by_d=sizes,grid=grid,threshold_probes=targeted,
                  additional_first_branch_cases=extra,additional_examples=extra_examples,
                  counterexamples=counterexamples,examples=examples,inputs_by_size=by_size)
    return result
