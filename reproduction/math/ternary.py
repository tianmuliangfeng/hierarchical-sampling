"""Check degree reduction by exact law enumeration and direct tree rewriting."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations_with_replacement, product
from math import prod


@cache
def partitions(mask):
    """Each first block contains the smallest remaining label."""
    if not mask:
        return ((),)
    bit = mask & -mask
    rest = mask ^ bit
    subset = rest
    result = []
    while True:
        block = bit | subset
        result.extend((block,) + part for part in partitions(mask ^ block))
        if not subset:
            break
        subset = (subset - 1) & rest
    # Prefer witnesses with higher degree at the top of the tree.
    return tuple(sorted(result, key=len, reverse=True))


def labels(mask):
    return tuple(i for i in range(mask.bit_length()) if mask >> i & 1)


def binary_comb(children):
    tree = children[0]
    for child in children[1:]:
        tree = tree, child
    return tree


def enumerate_laws(weights, p, cap):
    """Return one witness per (distribution, visited cut count), without pruning by support."""
    root = (1 << len(weights)) - 1
    mass = [sum(weights[i] for i in labels(s)) for s in range(root + 1)]

    @cache
    def solve(mask):
        if mask.bit_count() == 1:
            i = mask.bit_length() - 1
            return {(((i, F(1)),), 0): i}
        found = {}
        for blocks in partitions(mask):
            if not 2 <= len(blocks) <= cap:
                continue
            # Delete the lightest block first, breaking ties against later labels.
            ranked = sorted(blocks, key=lambda b: (mass[b], -(b & -b)))
            total = mass[mask]
            start = 0
            while (total - mass[ranked[start]]) * p.denominator >= mass[mask] * p.numerator:
                total -= mass[ranked[start]]
                start += 1
            lost = tuple(binary_comb(labels(b)) for b in ranked[:start])
            keep = ranked[start:]
            shares = [F(mass[b], total) for b in keep]
            for choice in product(*(solve(b).items() for b in keep)):
                law = tuple(sorted((i, share * x) for share, ((sub, _), _) in zip(shares, choice)
                                   for i, x in sub))
                cuts = int(bool(lost)) + sum(c for ((_, c), _) in choice)
                tree = lost + tuple(child for _, child in choice)
                found.setdefault((law, cuts), tree)
        return found

    result = solve(root)
    solve.cache_clear()
    return result


@cache
def binary_trees(mask):
    if mask.bit_count() == 1:
        return (mask.bit_length() - 1,)
    return tuple(pair for blocks in partitions(mask) if len(blocks) == 2
                 for pair in product(*(binary_trees(b) for b in blocks)))


@cache
def check_refinements(atoms, p):
    """Visit every split in every binary refinement of the labeled atoms in B."""
    def check(tree):
        if isinstance(tree, int):
            return atoms[tree]
        left, right = map(check, tree)
        assert max(left, right) * p.denominator < (left + right) * p.numerator
        return left + right

    trees = binary_trees((1 << len(atoms)) - 1)
    assert len(trees) == prod(range(1, 2 * len(atoms) - 2, 2))
    for tree in trees:
        assert check(tree) == sum(atoms)
    return len(trees)


def rewrite_and_verify(tree, weights, p, k, expected, stats, templates):
    """Scan in descending order. Reattach retained children under B, x and optional t."""
    a, tail = weights[k - 1], sum(weights[k:])

    @cache
    def leaves(v):
        if isinstance(v, int):
            return (v,)
        return tuple(i for c in v for i in leaves(c))

    def mass(v):
        return sum(weights[i] for i in leaves(v))

    def split(v):
        children = sorted(v, key=lambda c: (-mass(c), min(leaves(c))))
        total = 0
        for j, child in enumerate(children, 1):
            total += mass(child)
            if total >= p * mass(v):
                return children[:j], children[j:], total
        raise AssertionError("The full mass must reach the threshold")

    def transform(v):
        if isinstance(v, int):
            return v
        keep, lost, total = split(v)
        t = mass(v) - total
        assert 0 <= t <= tail < a
        rejected = (binary_comb(tuple(i for c in lost for i in leaves(c))),) if lost else ()
        retained = tuple(map(transform, keep))
        stats["degree_above_three"] += len(v) > 3
        stats["multiple_rejected"] += len(lost) > 1
        stats["uncut"] += not lost
        if len(keep) == 1:
            assert lost and mass(keep[0]) >= a
            stats["one_retained"] += 1
            return retained + rejected
        x = mass(keep[-1])
        atoms = tuple(map(mass, keep[:-1]))
        b = sum(atoms)
        assert b >= x >= a > t
        assert b < p * (b + x + t) <= b + x
        assert x > (1 - p) * b
        if len(atoms) > 1:
            templates.add((atoms, p))
            check_refinements(atoms, p)
        return (binary_comb(retained[:-1]), retained[-1]) + rejected

    def decode(v, cap):
        if isinstance(v, int):
            return ((v, F(1)),), 0
        assert 2 <= len(v) <= cap
        keep, lost, total = split(v)
        law = []
        cuts = int(bool(lost))
        for child in keep:
            sublaw, extra = decode(child, cap)
            cuts += extra
            law.extend((i, prob * F(mass(child), total)) for i, prob in sublaw)
        return tuple(sorted(law)), cuts

    def degree_valid(v):
        return isinstance(v, int) or (2 <= len(v) <= 3 and all(map(degree_valid, v)))

    assert decode(tree, len(weights)) == expected
    reduced = transform(tree)
    assert degree_valid(reduced) and sorted(leaves(reduced)) == list(range(len(weights)))
    assert decode(reduced, 3) == expected
    leaves.cache_clear()


def cases():
    for d in range(3, 7):
        for xs in combinations_with_replacement(range(1, 6 if d < 6 else 4), d):
            for p in (F(667, 1000), F(3, 4), F(9, 10)):
                yield "grid", xs[::-1], p
    for weights, p in (
        ((9, 1), F(9, 10)), ((81, 9, 1), F(9, 10)), ((6, 1, 1, 1), F(3, 4)),
        ((24, 18, 6, 1, 1), F(3, 4)), ((66, 24, 9, 1), F(9, 10)),
        ((9, 9, 9, 9, 1, 1, 1), F(3, 4)), ((18, 18, 18, 18, 18, 1, 1), F(9, 10)),
        ((9,) * 6 + (1,), F(9, 10)), ((1,) * 7, F(9, 10)),
        ((999999,) * 6 + (1,), F(999999, 1000000)),
    ):
        yield "examples", weights, p
    unit = 10**12
    for delta in (-1, 0, 1):
        yield "boundary", (6 * unit + delta, 3 * unit, 3 * unit, 3 * unit, unit), F(3, 4)


def run():
    stats, visits, templates = Counter(), Counter(), set()
    for kind, weights, p in cases():
        d = len(weights)
        k = next(i for i in range(1, d + 1) if weights[i - 1] >= p * sum(weights[i - 1:]))
        prefix = tuple(range(k))
        all_trees = enumerate_laws(weights, p, d)
        ternary = enumerate_laws(weights, p, 3)
        binary = enumerate_laws(weights, p, 2)
        assert binary.keys() <= ternary.keys() <= all_trees.keys()

        def full(outputs):
            return {key for key in outputs if tuple(i for i, _ in key[0]) == prefix}

        def laws(outputs):
            return {law for law, _ in outputs}

        complete = full(all_trees)
        assert complete and full(ternary) == complete
        assert all(i < k for law, _ in all_trees for i, _ in law)
        for key in complete:
            rewrite_and_verify(all_trees[key], weights, p, k, key, visits, templates)
        gap = laws(complete) - laws(binary)
        stats.update(inputs=1, full_laws=len(laws(complete)), full_law_cut_pairs=len(complete),
                     all_laws=len(laws(all_trees)), degree_le_3_laws=len(laws(ternary)),
                     full_laws_missing_in_binary=len(gap), binary_gap_inputs=int(bool(gap)),
                     one_head=int(k == 1), no_tail=int(k == d))
        stats[kind] += 1
        if weights == (81, 9, 1):
            assert ((0, F(9, 10)), (1, F(1, 10))) in gap
        if weights == (6, 1, 1, 1):
            assert k == 4
            assert ((0, F(6, 7)), (1, F(1, 7))) in laws(all_trees) - laws(ternary)
        if kind == "boundary":
            stop = next(i for i in range(1, d + 1) if sum(weights[:i]) >= p * sum(weights))
            assert k == 4 and stop == (4 if weights[0] < 6 * 10**12 else 3)
            flat = tuple((i, F(w, sum(weights[:stop]))) for i, w in enumerate(weights[:stop]))
            assert (flat, 1) in all_trees and (flat in laws(complete)) == (stop == 4)
    assert min(visits.values()) > 0
    return {"law_sets": stats, "visited_splits_in_rewritten_witnesses": visits,
            "distinct_refinement_templates": len(templates),
            "binary_refinements": sum(check_refinements(*row) for row in templates),
            "largest_number_of_atoms_in_B": max(len(atoms) for atoms, _ in templates)}


