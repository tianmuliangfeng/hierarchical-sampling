"""Compare integer cutoffs and likelihood ratios against direct branching."""
from fractions import Fraction
from itertools import product
import math

from check import PERCENT, decode, inspect, make_trees, stats


def branch_law(t, p):
    if not t.children:
        return {t.key: Fraction(1)}
    chosen = []
    m = 0
    for v in t.children:
        if Fraction(m, t.mass) < p:
            chosen.append(v)
            m += v.mass
    return {i: Fraction(v.mass, m) * q
            for v in chosen for i, q in branch_law(v, p).items()}


def run():
    assert __debug__
    n = 0
    for weights in product((1, 2, 7, 9), repeat=4):
        total = sum(weights)
        group = make_trees(weights, True)
        for u in PERCENT:
            report = inspect(weights, 0, group, u)
            reference = []
            for t in group[-1]:
                expected = branch_law(t, Fraction(u, 100))
                actual = decode(t, u)
                assert {i: Fraction(weights[i] * a, total * b) for i, (a, b) in actual.items()} == expected
                result = stats(actual, weights, total, 0)
                kl = sum(q * math.log(q * total / weights[i]) for i, q in expected.items())
                assert abs(kl - result["kl"]) < 1.e-14
                reference.append(kl)
                n += 1
            assert abs(report["opt"] - min(reference)) < 1.e-14
    print(n, "ordered-weight, tree and threshold combinations checked")


if __name__ == "__main__":
    run()
