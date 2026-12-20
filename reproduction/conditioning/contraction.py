"""Exhaustive four-answer comparison with one edge contraction at p = 9/10.

Uses the standard library only. The calculation starts from held-out score records
and independently generates the reduced trees by permuting five shapes.
"""
from collections import Counter
import csv
from decimal import Decimal as Dec, getcontext
from fractions import Fraction as Q
from functools import lru_cache
import hashlib
import heapq
from itertools import permutations
import json
from pathlib import Path
import platform
from statistics import median

HERE = Path(__file__).resolve().parent
getcontext().prec = 60
EPS = Dec("1e-52")
LABELS = (0, 1, 2, 3)
C = {m: Dec(9*m+1) * (Dec(9*m+1) / (9*m)).ln() for m in (1, 2)}
B = {m: c - 1 - c.ln() for m, c in C.items()}


def dec(x):
    return Dec(x.numerator) / x.denominator


@lru_cache(None)
def descendants(node):
    if type(node) is int:
        return (node,)
    return tuple(sorted(i for child in node for i in descendants(child)))


def join(*nodes):
    return tuple(sorted(nodes, key=descendants))


def all_shapes():
    # A four-leaf tree either splits into 1+3 (two shapes), 2+2, 1+1+2 or 1+1+1+1.
    shapes = [set() for _ in range(5)]
    for a, b, c, d in permutations(LABELS):
        shapes[0].add(join(a, join(b, join(c, d))))
        shapes[1].add(join(a, join(b, c, d)))
        shapes[2].add(join(join(a, b), join(c, d)))
        shapes[3].add(join(a, b, join(c, d)))
        shapes[4].add(join(a, b, c, d))
    assert list(map(len, shapes)) == [12, 4, 3, 6, 1]
    trees = sorted(set.union(*shapes), key=repr)
    assert len(trees) == 26
    return trees


TREES = all_shapes()


def evaluate_row(values):
    # Scale exact binary64 inputs to one integer grid, then normalize by their sum.
    dyadic = [Q(x) for x in values]
    den = max(q.denominator for q in dyadic)
    x = [int(q*den) for q in dyadic]
    assert min(x) > 0 and all(Q(v, den) == q for v, q in zip(x, dyadic))
    total = sum(x)
    w = tuple(Q(v, total) for v in x)
    order = sorted(LABELS, key=lambda i: (-x[i], i))
    k = next(n for n in range(1, 5) if 10*x[order[n-1]] >= 9*sum(x[i] for i in order[n-1:]))
    head, tail = set(order[:k]), set(order[k:])
    a, D = w[order[k-1]], sum((w[i] for i in tail), Q(0))
    assert a >= 9*D
    target = tuple(w[i]/(1-D) if i in head else Q(0) for i in LABELS)

    def mass(u):
        return sum(x[i] for i in descendants(u))

    def heap_entry(u):
        return mass(u), min(descendants(u)), u

    # Build the binary tree by merging the two smallest blocks. Mark the parent
    # of the entire tail block. Contract just its edge to its own parent.
    heap = list(map(heap_entry, LABELS))
    heapq.heapify(heap)
    marker = None
    sibling = None
    parent = None
    while len(heap) > 1:
        u, v = heapq.heappop(heap)[2], heapq.heappop(heap)[2]
        new = join(u, v)
        if marker in (u, v):
            parent, sibling = new, v if u == marker else u
        if 1 < k < 4 and set(descendants(u)) == tail:
            assert type(v) is int and w[v] == a
            marker = new
        heapq.heappush(heap, heap_entry(new))
    huffman = heap[0][2]

    def contract(tree):
        if tree == parent:
            return join(sibling, *marker)
        return tree if type(tree) is int else join(*(contract(u) for u in tree))

    adjusted = contract(huffman)
    assert huffman in TREES and adjusted in TREES
    if 1 < k < 4:
        assert marker is not None and parent is not None and adjusted != huffman
        b = Q(mass(sibling), total)
        assert b >= a and b*10 < 9*(a+b+D) <= 10*(a+b)
    else:
        assert adjusted == huffman
        b = None

    # For a fixed split and law cache only within the current score record.
    local_logs = {}
    split_cache = {}
    flags = set()

    def split(u):
        if u in split_cache:
            return split_cache[u]
        ordered = sorted(u, key=lambda v: (-mass(v), min(descendants(v))))
        if len(set(map(mass, ordered))) < len(ordered):
            flags.add("tie")
        need = (9*mass(u) + 9) // 10
        keep = 0
        chosen = []
        for child in ordered:
            keep += mass(child)
            chosen.append(child)
            if keep >= need:
                break
        assert 10*keep >= 9*mass(u) and 10*(keep - mass(chosen[-1])) < 9*mass(u)
        if 10*keep == 9*mass(u):
            flags.add("cutoff")
        ratio = Q(mass(u), keep)
        if ratio not in local_logs:
            local_logs[ratio] = dec(ratio).ln()
        split_cache[u] = ([(v, Q(mass(v), keep)) for v in chosen], local_logs[ratio])
        return split_cache[u]

    # Independently evaluate the visited-node expression and the leaf-law expression.
    costs, laws = {}, {}
    for tree in TREES:
        stack = [(tree, Q(1))]
        local = Dec(0)
        out = [Q(0)]*4
        while stack:
            u, prob = stack.pop()
            if type(u) is int:
                out[u] = prob
            else:
                transitions, log_ratio = split(u)
                local += dec(prob)*log_ratio
                stack.extend((v, prob*f) for v, f in transitions)
        law = tuple(out)
        if law not in costs:
            assert sum(out) == 1 and all(out[i] == 0 or out[i] >= w[i] for i in LABELS)
            costs[law] = sum((dec(out[i])*dec(out[i]/w[i]).ln() for i in LABELS if out[i]), Dec(0))
        assert abs(local-costs[law]) <= EPS
        laws[tree] = law

    full = {law for law in costs if {i for i in LABELS if law[i]} == head}
    H, G = laws[huffman], laws[adjusted]
    assert H in full and G in full
    assert all({i for i in LABELS if f[i]} <= head for f in costs)
    assert all(costs[f] > costs[H] for f in costs if f not in full)
    assert all(costs[f] <= costs[H] + EPS for f in full)
    if b is not None:
        group = set(descendants(parent)) - tail
        assert sum(w[i] for i in group) == a+b
        expected = tuple(w[i]*(1+D/(a+b)) if i in group else w[i] if i in head else Q(0)
                         for i in LABELS)
        assert G == expected
        assert abs(costs[G]-dec(a+b+D)*dec(1+D/(a+b)).ln()) < EPS
        assert costs[G] < costs[H]
    assert abs(costs[H]-dec(a+D)*dec(1+D/a).ln()) < EPS

    # Certify exact minimizers without relying on equality of rounded logarithms.
    # For k=3 the only lost label in the full class is a single leaf. Gains
    # go to one subset proportionally, and its larger mass strictly reduces KL.
    if k == 3:
        recipient_mass = {}
        for law in full:
            gain = {i for i in head if law[i] > w[i]}
            s = sum(w[i] for i in gain)
            assert all(law[i] == w[i]*(1+D/s) if i in gain else law[i] == w[i] for i in head)
            recipient_mass[law] = s
        best = max(recipient_mass.values())
        optima = {law for law, s in recipient_mass.items() if s == best}
        assert (target in full) == (x[order[1]] < 9*x[order[2]])
        if w[order[0]] > a + D and w[order[0]] > w[order[1]]:
            assert b == w[order[1]]
            flags.add("second_and_third_receive_gain")
    else:
        # For k=1,2,4 a feasible conditional law exactly minimizes KL.
        assert target in full
        optima = {target}
    optimum = min(costs.values())
    assert all(abs(costs[f]-optimum) <= EPS for f in optima)
    assert all(costs[f] > optimum for f in costs if f not in optima)
    if target in full:
        assert optima == {target} and abs(optimum + dec(1-D).ln()) < EPS
    else:
        assert optimum > -dec(1-D).ln()
    row = dict(k=k, D=dec(D), a=dec(a), b=dec(b) if b is not None else None,
               original_order=list(order), sorted_weights=[dec(w[i]) for i in order],
               J_star=optimum, conditioning_feasible=target in full, root_contraction=parent == huffman,
               optimum_laws=len(optima), optimum_trees=sum(f in optima for f in laws.values()),
               incomplete_trees=sum(law not in full for law in laws.values()), events=sorted(flags))
    for m, law in [(1, H), (2, G)]:
        cost = costs[law]
        gap = cost - optimum
        ratio = cost / optimum if optimum else None
        assert 0 <= gap <= B[m]
        if m == 1 or k > 1:
            assert cost <= C[m]*dec(D) + EPS
        if ratio is not None:
            assert Dec(1) <= ratio < C[m]
        row[f"m{m}"] = dict(J=cost, ratio=ratio, gap=gap, gap_fraction=gap/B[m],
                            conditioning=law == target, optimal=law in optima,
                            output_sorted=[str(law[i]) for i in order])
    row["reduction"] = costs[H] - costs[G]
    return row


def summarize(data):
    report = dict(n=len(data), conditioning_feasible=sum(r["conditioning_feasible"] for r in data),
                  strict_improvements=sum(r["reduction"] > 0 for r in data),
                  incomplete_trees=sum(r["incomplete_trees"] for r in data),
                  pairs_with_incomplete_tree=sum(bool(r["incomplete_trees"]) for r in data),
                  pairs_with_sibling_tie=sum("tie" in r["events"] for r in data),
                  pairs_with_cutoff_equality=sum("cutoff" in r["events"] for r in data),
                  only_second_and_third_gain=sum("second_and_third_receive_gain" in r["events"] for r in data),
                  root_contractions=sum(r["root_contraction"] for r in data))
    for m in ("m1", "m2"):
        entries = [r[m] for r in data]
        ratios = [e["ratio"] for e in entries if e["ratio"] is not None]
        gaps = [e["gap"] for e in entries]
        report[m] = dict(optimal=sum(e["optimal"] for e in entries),
                         conditioning=sum(e["conditioning"] for e in entries),
                         defined_ratios=len(ratios),
                         max_ratio=max(ratios) if ratios else None,
                         median_ratio=median(ratios) if ratios else None,
                         max_gap=max(gaps), median_gap=median(gaps),
                         max_gap_fraction=max(e["gap_fraction"] for e in entries))
    return report


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    path = HERE / "scores.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "2ee3101aeaf150eb0daee680010c74542d86f48b056deeeb0b66fede43a81e58"
    rows = []
    with path.open(encoding="ascii", newline="") as stream:
        for r in csv.DictReader(stream):
            x = [float(r[i]) for i in "ABCD"]
            if r["task"] == "ag_news":
                x = [x[(j+int(r["rotation"])) % 4] for j in LABELS]
            row = evaluate_row(x)
            row.update(id=r["model"]+"/"+r["prompt_sha256"], task=r["task"], language=r["language"],
                       group=r["group"], rotation=int(r["rotation"]))
            rows.append(row)
    assert len(set(r["id"] for r in rows)) == len(rows) == 5120
    counts = Counter(r["k"] for r in rows)
    assert counts == {1: 2986, 2: 368, 3: 171, 4: 1595}
    interior = [r for r in rows if 1 < r["k"] < 4]
    assert all(r["m1"]["optimal"] == (r["k"] in (1, 4)) for r in rows)
    extremes = {}
    for j in ("m1", "m2"):
        for field in ("ratio", "gap"):
            subset = interior if field == "ratio" else rows
            best = max(subset, key=lambda r: r[j][field])
            assert sum(r[j][field] == best[j][field] for r in subset) == 1
            extremes[j+"_"+field] = best
    assert len({r["id"] for r in extremes.values()}) == 4
    # Independently generated 50-digit summary from the laminar-family enumeration.
    old = json.loads((HERE / "verification.json").read_bytes())
    assert old["vectors_sha256"] == digest
    for label, key in [("m1_ratio", "interior_ratio_max"), ("m1_gap", "all_gap_max")]:
        r, prior = extremes[label], old[key]
        assert r["id"] == prior["id"] and r["k"] == prior["k"]
        for x, name in [(r["J_star"], "J_star"), (r["m1"]["J"], "J_H"), (r["m1"]["ratio"], "ratio"),
                        (r["m1"]["gap"], "absolute_gap"), (r["D"], "D")]:
            assert abs(x-Dec(prior[name])) < Dec("1e-44")
    assert abs(median(r["m1"]["ratio"] for r in interior)-Dec(old["interior_ratio_median"])) < Dec("1e-44")
    summary = summarize(interior)
    assert summary["n"] == summary["strict_improvements"] == 539
    assert summary["m2"]["optimal"] == 370 and summary["m2"]["conditioning"] == 368
    assert summary["conditioning_feasible"] == 537
    assert summary["only_second_and_third_gain"] == 171
    assert all(r["optimum_trees"] == 1 for r in rows if not r["conditioning_feasible"])
    overall = summarize(rows)
    assert overall["incomplete_trees"] == 29559 and summary["pairs_with_incomplete_tree"] == 91
    assert overall["pairs_with_sibling_tie"] == 1 and overall["pairs_with_cutoff_equality"] == 0
    assert all(r["m2"]["optimal"] == (r["k"] == 2 or not r["conditioning_feasible"]) for r in interior)
    assert all(r["root_contraction"] == (r["k"] == 2) for r in interior)
    result = dict(python=platform.python_version(), precision=getcontext().prec, scores_sha256=digest,
                  threshold="9/10", shapes=len(TREES), total_tree_evaluations=len(rows)*len(TREES),
                  constants={f"m{m}": dict(factor=C[m], additive=B[m], maximizing_tail=1-1/C[m])
                             for m in (1, 2)},
                  interior=summary, all_pairs=overall,
                  by_k={k: summarize([r for r in rows if r["k"] == k]) for k in sorted(counts)},
                  extrema=extremes, nonattainment=[r for r in rows if not r["conditioning_feasible"]],
                  introductory_example=evaluate_row([66, 24, 9, 1]),
                  boundary_example=evaluate_row([81, 81, 9, 1]),
                  nonoptimal_nonconditioning_example=evaluate_row([85, 81, 9, 1]))
    counter = result["nonoptimal_nonconditioning_example"]
    assert not counter["conditioning_feasible"] and not counter["m2"]["optimal"]
    output = json.dumps(result, indent=2, default=str) + "\n"
    (HERE / "contraction.json").write_text(output, encoding="ascii", newline="\n")
    print(json.dumps({k: result[k] for k in ("constants", "interior", "all_pairs")}, indent=2, default=str))
    for label, r in extremes.items():
        print(label, r["id"], r["task"], r["language"], r["k"], r["D"], r["J_star"])
        for m in ("m1", "m2"):
            print(m, *(r[m][key] for key in ("J", "ratio", "gap", "gap_fraction")))


if __name__ == "__main__":
    main()
