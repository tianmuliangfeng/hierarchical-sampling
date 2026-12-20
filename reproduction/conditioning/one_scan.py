"""Exact standalone check of both minima in Algorithm 1 after sorting.

The given positive integer weights share denominator M = sum(weights).
For p = u/v, the scan stores u*M times each minimum and u*M*D.
None represents an empty minimum (+infinity). The direct test separately
enumerates the suffixes and the strict head-only inequalities.
"""
from collections import Counter
from itertools import combinations_with_replacement


THRESHOLDS = ((667, 1000), (7, 10), (3, 4), (4, 5), (9, 10), (999, 1000))


def scan(weights, u, v):
    remaining = sum(weights)
    L1 = None
    L2 = None
    for rank, x in enumerate(weights, 1):
        remaining -= x
        z = u * remaining - (v - u) * x
        if z <= 0:
            D = u * remaining
            return rank, D, L1, L2, L1 is None or L1 > D, L2 is None or L2 > D
        if L1 is None or z < L1:
            L1 = z
        if rank >= 2 and (L2 is None or z < L2):
            L2 = z
    raise AssertionError("The last positive leaf must end the scan")


def check(weights, u, v, counts):
    k, D, L1, L2, binary, one = scan(weights, u, v)
    # Compute the stopping index directly from inclusive suffix sums.
    stop = next(j + 1 for j, x in enumerate(weights) if v*x >= u*sum(weights[j:]))
    assert k == stop and D == u*sum(weights[stop:])
    counts["total"] += 1
    counts["stop_equality"] += v*weights[k-1] == u*sum(weights[k-1:])
    # Compute slacks on the truncated head, independently of the scan state.
    tests = [u*sum(weights[j+1:stop]) - (v-u)*weights[j] for j in range(stop-1)]
    assert L1 == (min(tests)+D if tests else None)
    assert L2 == (min(tests[1:])+D if len(tests)>1 else None)
    assert binary == all(t > 0 for t in tests)
    assert one == all(t > 0 for t in tests[1:])
    assert not binary or one
    if k == 1 or k == len(weights):
        # No feasibility claim about exactly one cut at the endpoints.
        counts["singleton" if k == 1 else "zero_tail"] += 1
        return
    counts["interior"] += 1
    counts["binary"] += binary
    counts["one_cut"] += one
    counts["one_cut_only"] += one and not binary
    counts["neither_test"] += not one
    counts["weight_tie"] += len(set(weights)) < len(weights)
    counts["empty_L2"] += L2 is None
    counts["any_head_equality"] += 0 in tests
    counts["L1_equals_D"] += L1 == D
    counts["L2_equals_D"] += L2 == D
    counts["one_cut_only_rank1_equality"] += one and tests[0] == 0
    assert L1 != D or not binary
    assert L2 != D or not one


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    # Boundary examples are separate from the grid counts.
    assert scan((9, 3, 1), 3, 4) == (2, 3, 3, None, False, True)
    assert scan((10, 3, 1), 3, 4) == (2, 3, 2, None, False, True)
    assert scan((24, 18, 6, 1, 1), 3, 4) == (3, 6, 6, 6, False, False)
    assert scan((3, 1), 3, 4) == (1, 3, None, None, True, True)
    assert scan((1, 1), 3, 4) == (2, 0, 2, None, True, True)
    counts = Counter()
    for d in range(2, 9):
        for base in combinations_with_replacement(range(1, 11), d):
            for u, v in THRESHOLDS:
                check(base[::-1], u, v, counts)
    assert counts["binary"] + counts["one_cut_only"] == counts["one_cut"]
    assert counts["one_cut"] + counts["neither_test"] == counts["interior"]
    assert counts["singleton"] + counts["zero_tail"] + counts["interior"] == counts["total"]
    assert counts == {
        "total": 262482, "stop_equality": 6071, "singleton": 118, "zero_tail": 231458,
        "interior": 30906, "binary": 30461, "one_cut": 30471, "one_cut_only": 10,
        "neither_test": 435, "weight_tie": 29859, "empty_L2": 351,
        "any_head_equality": 147, "L1_equals_D": 147, "L2_equals_D": 145,
        "one_cut_only_rank1_equality": 2,
    }
    print("Algorithm 1 verified both running minima on the integer grid.")
    for key, n in sorted(counts.items()):
        print("scan", key, n)


if __name__ == "__main__":
    main()
