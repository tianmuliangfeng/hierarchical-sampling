"""Standalone exact check of the four-leaf contraction counterexample. Run python -B witness.py."""
from fractions import Fraction as Q
from itertools import combinations, product

WEIGHTS = (85, 81, 9, 1)
TOTAL = sum(WEIGHTS)
P = Q(9, 10)
TERMS = 14
W = {v: Q(v, TOTAL) for v in WEIGHTS}


def partitions(labels):
    """Each block containing the first unused label is chosen exactly once."""
    if not labels:
        yield ()
        return
    first, *others = labels
    for size in range(len(others) + 1):
        for subset in combinations(others, size):
            rest = tuple(v for v in others if v not in subset)
            for suffix in partitions(rest):
                yield ((first, *subset), *suffix)


def trees(labels):
    if len(labels) == 1:
        yield labels[0]
        return
    for blocks in partitions(labels):
        if len(blocks) >= 2:
            yield from product(*(trees(block) for block in blocks))


def mass(tree):
    return tree if isinstance(tree, int) else sum(map(mass, tree))


def first_label(tree):
    return WEIGHTS.index(tree) if isinstance(tree, int) else min(map(first_label, tree))


def draw(tree, probability=Q(1)):
    if isinstance(tree, int):
        yield tree, probability
        return
    chosen, subtotal = [], 0
    for child in sorted(tree, key=lambda t: (-mass(t), first_label(t))):
        chosen.append(child)
        subtotal += mass(child)
        if subtotal >= P * mass(tree):
            break
    for child in chosen:
        yield from draw(child, probability * Q(mass(child), subtotal))


def log_interval(r):
    """Rational enclosure of log(r) for r >= 1 by the inverse hyperbolic tangent series."""
    assert r >= 1
    t = (r - 1) / (r + 1)
    lower = sum(2 * t**j / j for j in range(1, 2 * TERMS, 2))
    j = 2 * TERMS + 1
    # Bound every omitted denominator below by j and sum the remaining geometric series.
    upper = lower + 2 * t**j / (j * (1 - t*t))
    return lower, upper


def evaluate(tree):
    law = dict(draw(tree))
    assert sum(law.values()) == 1 and all(f >= W[v] for v, f in law.items())
    lo = hi = Q(0)
    for v, f in law.items():
        left, right = log_interval(f / W[v])
        lo += f * left
        hi += f * right
    return tuple(law.get(v, Q(0)) for v in WEIGHTS), lo, hi


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    all_trees = list(trees(WEIGHTS))
    assert len(all_trees) == len(set(all_trees)) == 26
    table = {tree: evaluate(tree) for tree in all_trees}
    original = (85, (81, (9, 1)))
    contracted = (85, (81, 9, 1))
    alternative = ((85, 9, 1), 81)
    tags = {original: "Huffman", contracted: "Contracted", alternative: "Optimum"}
    assert table[original][0] == (W[85], W[81], Q(10, TOTAL), 0)
    assert table[contracted][0] == (W[85], W[81]*Q(91, 90), W[9]*Q(91, 90), 0)
    assert table[alternative][0] == (W[85]*Q(95, 94), W[81], W[9]*Q(95, 94), 0)
    target = (Q(85, 175), Q(81, 175), Q(9, 175), 0)
    assert all(row[0] != target for row in table.values())
    assert all(table[alternative][2] < row[1] for tree, row in table.items() if tree != alternative)
    assert table[contracted][2] < table[original][1]
    assert all(hi - lo < Q(1, 10**22) for _, lo, hi in table.values())
    gap_lower = table[contracted][1] - table[alternative][2]
    gap_upper = table[contracted][2] - table[alternative][1]
    assert Q(13335, 10**10) < gap_lower < gap_upper < Q(13336, 10**10)

    print("Four labeled leaves of weights (85,81,9,1)/176 at p = 9/10.")
    print("Each tuple lists unordered children. The leaf names are their unnormalized weights.")
    print("All 26 reduced rooted trees are enumerated, with every arity allowed.")
    print("Mass ties favor the earliest descendant in the input order. Equality stops the scan.")
    print("Output entries are exact fractions in descending input order.")
    print("KL is output to source in nats. Decimal values are for display only.")
    print("A 14-term rational series plus a geometric remainder bounds each KL")
    print("in an interval narrower than 1e-22 nats. Only exact rational comparisons are used.")
    print()
    print(" #  Tree                Output law                                     KL (nats)         Tag")
    for idx, (tree, (law, lo, hi)) in enumerate(table.items(), 1):
        desc = str(tree).replace(" ", "")
        output = "(" + ",".join(map(str, law)) + ")"
        print(f"{idx:2}  {desc:<19} {output:<46} {float((lo+hi)/2):.15f} {tags.get(tree, '')}".rstrip())
    print()
    print("Every tree misses the conditional law on leaves 85, 81 and 9.")
    print("Huffman splits 85 from (81,(9,1)). Contracting the last two splits gives")
    print("(85,(81,9,1)) and redistributes the lost unit over 81 + 9 = 90 units.")
    print("The unique minimizer is (81,(85,9,1)), shown above with the root children reversed.")
    print("It keeps both root branches and shares that unit over 85 + 9 = 94 units.")
    print("The contracted KL exceeds the minimum by strictly between 0.0000013335")
    print("and 0.0000013336 nats. The contracted tree strictly improves on Huffman.")


if __name__ == "__main__":
    main()
