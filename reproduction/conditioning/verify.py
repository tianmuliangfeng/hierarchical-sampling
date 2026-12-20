"""Independent four-label enumeration and high-precision KL check. Standard library only."""
import csv
from collections import Counter, defaultdict
from decimal import Decimal, getcontext
from fractions import Fraction
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import statistics

HERE = Path(__file__).resolve().parent
LEAVES = (1, 2, 4, 8)
ROOT = sum(LEAVES)
getcontext().prec = 50
EPS = Decimal("1e-44")
BOUND = -10 * (Decimal(9) / 10).ln()


def children(internal):
    """Encode a tree by the family of leaf sets below its internal vertices."""
    nodes = set(LEAVES).union(internal, {ROOT})
    by_parent = defaultdict(list)
    for u in nodes - {ROOT}:
        parent = min((v for v in nodes if u != v and (u & v) == u), key=int.bit_count)
        by_parent[parent].append(u)
    assert set(by_parent) == nodes.difference(LEAVES)
    assert all(len(ch) >= 2 and sum(ch) == v for v, ch in by_parent.items())
    return dict(by_parent)


def trees():
    # In a reduced tree on four leaves, at most two internal nodes are non-root.
    candidates = sorted(set(range(1, ROOT)) - set(LEAVES))
    for size in range(3):
        for family in combinations(candidates, size):
            if all((x & y) in (0, x, y) for x, y in combinations(family, 2)):
                yield family, children(family)


ALL = dict(trees())


def huffman(mass):
    queue = list(LEAVES)
    sets = []
    while len(queue) > 1:
        queue.sort(key=lambda u: (mass[u], u & -u))
        u = queue[0] | queue[1]
        queue[:2] = [u]
        if u != ROOT:
            sets.append(u)
    return tuple(sorted(sets))


def decimal(x):
    return Decimal(x.numerator) / x.denominator


def examine(weights):
    # Each leaf is a single bit. Exact fractions retain the archived binary64 values.
    base = {u: Fraction(w) for u, w in zip(LEAVES, weights)}
    assert len(base) == 4 and min(base.values()) > 0
    mass = {v: sum(base[u] for u in LEAVES if v & u) for v in range(1, ROOT + 1)}
    w = {u: base[u] / mass[ROOT] for u in LEAVES}
    order = sorted(LEAVES, key=lambda u: (-w[u], u))
    k = next(j for j in range(1, 5) if w[order[j - 1]] >= 9 * sum(w[u] for u in order[j:]))
    head = set(order[:k])
    a, D = w[order[k - 1]], sum((w[u] for u in order[k:]), Fraction())
    events = set()
    cache = {}

    def conditional(node, child_set):
        key = (node, tuple(sorted(child_set)))
        if key in cache:
            return cache[key]
        line = sorted(child_set, key=lambda u: (-mass[u], u & -u))
        if len({mass[u] for u in line}) < len(line):
            events.add("tied_sibling_masses")
        kept = []
        total = 0
        while total * 10 < 9 * mass[node]:
            u = line[len(kept)]
            kept.append(u)
            total += mass[u]
        if total * 10 == 9 * mass[node]:
            events.add("exact_local_cutoff")
        cache[key] = [(u, mass[u] / total) for u in kept]
        return cache[key]

    def output(tree, node, prob):
        if node in LEAVES:
            yield node, prob
        else:
            for u, q in conditional(node, tree[node]):
                yield from output(tree, u, prob * q)

    # Deduplicate identical output laws before evaluating any logarithms.
    laws = {family: tuple(sorted(output(tree, ROOT, Fraction(1)))) for family, tree in ALL.items()}
    h = laws[huffman(mass)]
    assert set(dict(h)) == head and set.union(*(set(dict(f)) for f in laws.values())) == head
    changes = [(u, f - w[u]) for u, f in h if f != w[u]]
    assert (not D and not changes) or (len(changes) == 1 and changes[0][1] == D and w[changes[0][0]] == a)
    kl = {}
    for f in set(laws.values()):
        assert sum(q for _, q in f) == 1 and all(q >= w[u] for u, q in f)
        kl[f] = sum((decimal(q) * decimal(q / w[u]).ln() for u, q in f if q != w[u]), Decimal(0))
    high = kl[h]
    low = min(kl.values())
    assert high <= BOUND * decimal(D) + EPS
    outside = 0
    better_allocation = False
    for f in laws.values():
        if len(f) == k:
            assert kl[f] <= high + EPS
            # The strict secant condition uses only exact rational arithmetic.
            if any(q > w[u] and (q - w[u]) * a < D * w[u] for u, q in f):
                better_allocation = True
                assert kl[f] < high
        else:
            assert kl[f] > high
            outside += 1
    assert better_allocation == (low < high)
    target = tuple(sorted((u, w[u] / (1 - D)) for u in head))
    exact_conditioning = target in kl
    if k == 3:
        # Integer test of the two obstructions, with equality included.
        den = max(base[u].denominator for u in order)
        ints = [base[u].numerator * (den // base[u].denominator) for u in order]
        assert all(Fraction(i, den) == base[u] for i, u in zip(ints, order))
        first = 10 * (ints[0] + ints[1]) >= 9 * sum(ints)
        second = ints[1] >= 9 * ints[2]
        assert second == (first and second) == (not exact_conditioning)
        if first:
            events.add("top_two_reach_cutoff")
        if second:
            events.add("second_at_least_nine_times_third")
    lower = -decimal(1 - D).ln()
    assert low + EPS >= lower
    if exact_conditioning:
        assert abs(low - lower) <= EPS
    else:
        assert low > lower
    if k == 4:
        assert high == low == 0 and D == 0
    if k == 1:
        assert len(kl) == 1 and high == low
    answer = dict(k=k, w=[decimal(w[u]) for u in order], D=decimal(D), a=decimal(a),
                J_H=high, J_star=low, ratio=high / low if low else None, lower=lower,
                absolute_gap=high - low, conditioning=exact_conditioning, outside=outside,
                strict_suboptimality=better_allocation, events=sorted(events))
    if weights == [66, 24, 9, 1]:
        # Inner clusters AB, CD for paired. CD, BCD for Huffman. BC, ABC for D first.
        examples = {"paired": ((3, 12), (66, 24, 0, 0), 90),
                    "Huffman": ((12, 14), (66, 24, 10, 0), 100),
                    "D_first": ((6, 7), (66, 24, 9, 0), 99)}
        for name, (family, numerators, denominator) in examples.items():
            law = laws[family]
            probabilities = [dict(law).get(u, Fraction()) for u in LEAVES]
            assert probabilities == [Fraction(x, denominator) for x in numerators]
            tv = sum(abs(v - w[u]) for v, u in zip(probabilities, LEAVES)) / 2
            assert tv == Fraction(1, 10 if name == "paired" else 100)
            answer[name] = dict(probabilities=list(map(str, probabilities)), TV=decimal(tv), KL=kl[law])
        assert answer["Huffman"]["KL"] == high and answer["D_first"]["KL"] == low
        assert (f"{high:.5f}", f"{low:.5f}", f"{high-low:.6f}", f"{100*(high/low-1):.2f}") == (
            "0.01054", "0.01005", "0.000486", "4.83")
    return answer


def quantile(values, rank):
    data = sorted(values)
    i, f = divmod((len(data) - 1) * rank, 100)
    return data[i] if f == 0 else data[i] + f * (data[i + 1] - data[i]) / 100


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    assert Counter(map(len, ALL)) == {0: 1, 1: 10, 2: 15}
    assert Counter(tuple(sorted(v.bit_count() for v in t[ROOT])) for t in ALL.values()) == {
        (1, 3): 16, (2, 2): 3, (1, 1, 2): 6, (1, 1, 1, 1): 1}
    src = HERE / "scores.csv"
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    assert sha == "2ee3101aeaf150eb0daee680010c74542d86f48b056deeeb0b66fede43a81e58"
    pairs, groups = [], defaultdict(set)
    with src.open(encoding="ascii", newline="") as fh:
        for r in csv.DictReader(fh):
            rot = int(r["rotation"])
            values = [float(r[x]) for x in "ABCD"]
            if r["task"] == "ag_news":
                values = values[rot:] + values[:rot]
            result = examine(values)
            result.update(id=r["model"] + "/" + r["prompt_sha256"], task=r["task"],
                          group=r["group"], language=r["language"], rotation=rot)
            pairs.append(result)
            groups[r["model"], r["task"]].add(r["group"])
    assert len({row["id"] for row in pairs}) == len(pairs) == 5120
    assert len(groups) == 4
    assert all(len(g) == (128 if task == "belebele" else 256) for (_, task), g in groups.items())
    interior = [r for r in pairs if r["k"] in (2, 3)]
    ratios = [r["ratio"] for r in interior]
    gaps = [r["absolute_gap"] for r in interior]
    ratio_max = max(interior, key=lambda r: r["ratio"])
    gap_max = max(pairs, key=lambda r: r["absolute_gap"])
    assert ratio_max["id"] != gap_max["id"]
    assert ratio_max["group"] != gap_max["group"]
    assert (ratio_max["task"], ratio_max["language"], ratio_max["id"].split("/")[0]) == (
        "belebele", "es", "lfm12")
    assert (gap_max["task"], gap_max["language"], gap_max["id"].split("/")[0]) == (
        "belebele", "zh", "qwen15")
    for r, expected in [(ratio_max, (3, "0.004351", "0.004574", "1.0512", "0.000223", "0.00434")),
                        (gap_max, (2, "0.040305", "0.041617", "1.0325", "0.001311", "0.03950"))]:
        assert (r["k"], format(r["J_star"], ".6f"), format(r["J_H"], ".6f"), format(r["ratio"], ".4f"),
                format(r["absolute_gap"], ".6f"), format(r["D"], ".5f")) == expected
    assert all(Decimal(1) < q < BOUND for q in ratios)
    assert format(statistics.median(ratios), ".4f") == "1.0158"
    assert format(BOUND, ".4f") == "1.0536" and BOUND < Decimal("1.054")
    assert gap_max["absolute_gap"] < Decimal(".00132")
    assert len(interior) == 539 and sum(r["k"] == 1 for r in pairs) == 2986
    assert sum(r["k"] == 4 for r in pairs) == 1595
    assert all(r["strict_suboptimality"] for r in interior)
    assert sum(bool(r["outside"]) for r in interior) == 91
    assert sum(r["outside"] for r in pairs) == 29559
    cannot_condition = [r for r in interior if not r["conditioning"]]
    assert len(cannot_condition) == 2
    counts = Counter((int("top_two_reach_cutoff" in r["events"]),
                      int("second_at_least_nine_times_third" in r["events"]))
                     for r in pairs if r["k"] == 3)
    assert sum(counts.values()) == 171 and counts[1, 1] == 2 and counts[0, 1] == 0
    obstruction = {f"first_{i}_second_{j}": counts[i, j] for i in (0, 1) for j in (0, 1)}
    by_k = {}
    for k in range(1, 5):
        sample = [r for r in pairs if r["k"] == k]
        by_k[k] = dict(pairs=len(sample), exact_conditioning=sum(r["conditioning"] for r in sample),
                       pairs_with_incomplete_tree=sum(bool(r["outside"]) for r in sample),
                       strictly_worse_incomplete_trees=sum(r["outside"] for r in sample))
    result = dict(python=platform.python_version(), precision=getcontext().prec, vectors_sha256=sha,
                  trees=len(ALL), evaluations=len(ALL) * len(pairs), pairs=len(pairs),
                  pairs_by_k=dict(sorted(Counter(r["k"] for r in pairs).items())),
                  details_by_k=by_k, conditioning_unattained=cannot_condition,
                  k3_obstruction_integer_check=obstruction,
                  pairs_with_a_sibling_tie=sum("tied_sibling_masses" in r["events"] for r in pairs),
                  pairs_with_a_cut_at_equality=sum("exact_local_cutoff" in r["events"] for r in pairs),
                  pairs_with_an_incomplete_competitor=sum(bool(r["outside"]) for r in pairs),
                  trees_with_incomplete_support=sum(r["outside"] for r in pairs),
                  interior=len(interior), interior_conditioning_attained=sum(r["conditioning"] for r in interior),
                  interior_strict_suboptimality=sum(r["strict_suboptimality"] for r in interior),
                  interior_with_incomplete_competitor=sum(bool(r["outside"]) for r in interior),
                  interior_all_trees_share_support=sum(not r["outside"] for r in interior),
                  interior_ratio_median=statistics.median(ratios), interior_ratio_p95=quantile(ratios, 95),
                  interior_ratio_max=ratio_max, interior_gap_median=statistics.median(gaps),
                  interior_gap_p95=quantile(gaps, 95), all_gap_max=gap_max,
                  C_p=BOUND, example=examine([66, 24, 9, 1]))
    ref = json.loads((HERE / "archive_replay.json").read_bytes())
    assert ratio_max["id"] == ref["interior"]["argmax"]
    for x, y in [(statistics.median(ratios), ref["interior"]["median"]),
                 (quantile(ratios, 95), ref["interior"]["p95"]),
                 (max(ratios), ref["interior"]["max"]),
                 (gap_max["absolute_gap"], ref["absolute_max"])]:
        assert abs(x - Decimal(y)) < Decimal("1e-14")
    payload = json.dumps(result, indent=2, default=str) + "\n"
    (HERE / "verification.json").write_text(payload, encoding="ascii", newline="\n")
    print(payload)


if __name__ == "__main__":
    main()
