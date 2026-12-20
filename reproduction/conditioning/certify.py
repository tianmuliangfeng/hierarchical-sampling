"""Check frozen-sample ranks, ties and displayed KL figures with rational bounds."""
from collections import Counter
import csv
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from verify import ALL, LEAVES, ROOT
from witness import log_interval

HERE = Path(__file__).resolve().parent
BLOCKS = [(a, b) for a, b in combinations(range(1, ROOT), 2) if not a & b]


def laws(m):
    """A child survives iff the total mass of its predecessors is below 90%."""
    priority = [(-v, i & -i) for i, v in enumerate(m)]
    for tree in ALL.values():
        output = dict.fromkeys(LEAVES, Q(0))
        queue = [(ROOT, Q(1))]
        while queue:
            node, prob = queue.pop()
            if node in output:
                output[node] = prob
                continue
            children = tree[node]
            kept = [i for i in children
                    if 10 * sum(m[j] for j in children if priority[j] < priority[i]) < 9 * m[node]]
            total = sum(m[i] for i in kept)
            queue.extend((i, prob * Q(m[i], total)) for i in kept)
        assert sum(output.values()) == 1
        yield tuple(output.values())


def kl(q, w):
    lower = upper = Q(0)
    for f, v in zip(q, w):
        if f and f != v:
            lo, hi = log_interval(f / v)
            lower += f * lo
            upper += f * hi
    return lower, upper


def interior(outputs, w, k, uid):
    """Use the observed recipient sets and bound every competing KL directly."""
    assert k == 2 or (k == 3 and w[0] > max(w[1], w[2] + w[3]))
    costs = {q: kl(q, w) for q in outputs}
    best = min(costs, key=lambda q: costs[q][1])
    low, high = costs[best]
    assert 0 < low <= high < min(costs[q][0] for q in costs if q != best)
    tail = sum(w[k:])
    conditional = tuple(v / (1-tail) if i < k else Q(0) for i, v in enumerate(w))
    assert (conditional in outputs) == (conditional == best) == (k == 2 or w[1] < 9*w[2])
    row = dict(id=uid, k=k, optimum=(low, high))
    for method in (1, 2):
        scale = 1 + tail / sum(w[k-method:k])
        law = w[:k-method] + tuple(v * scale for v in w[k-method:k]) + (Q(0),) * (4-k)
        a, b = costs[law]
        if method == 2:
            assert (law == best) == (k == 2 or conditional not in outputs)
        tag = "m" + str(method)
        row[tag] = (a, b)
        row[tag + "_gap"] = (a-high, b-low) if law != best else (Q(0), Q(0))
        row[tag + "_ratio"] = (a/high, b/low) if law != best else (Q(1), Q(1))
    assert row["m2"][1] < row["m1"][0]
    assert all(costs[q][0] > row["m1"][1] for q in outputs if not all(q[:k]))
    return row


def display(bounds, digits, reference):
    """The entire enclosure must lie strictly inside one rounding cell."""
    lo, hi = bounds
    scale = 10**digits
    n = round(lo * scale)
    assert 2*n-1 < 2*lo*scale <= 2*hi*scale < 2*n+1
    assert n == round(Q(reference) * scale)
    return f"{n // scale}.{n % scale:0{digits}d}"


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    source = HERE / "scores.csv"
    ref = json.loads((HERE / "contraction.json").read_bytes())
    assert sha256(source.read_bytes()).hexdigest() == ref["scores_sha256"]
    assert len(BLOCKS) == 25 and len(ALL) == 26
    panels, missing, ties, rows = Counter(), Counter(), [], []
    with source.open(encoding="ascii", newline="") as file:
        for r in csv.DictReader(file):
            uid = r["model"] + "/" + r["prompt_sha256"]
            x = [float(r[i]).as_integer_ratio() for i in "ABCD"]
            shift = int(r["rotation"]) if r["task"] == "ag_news" else 0
            den = max(d for _, d in x)
            weights = [n * (den // d) for n, d in x[shift:] + x[:shift]]
            m = [sum(v for i, v in zip(LEAVES, weights) if i & mask) for mask in range(ROOT+1)]
            for a, b in BLOCKS:
                assert m[a] != 9*m[b] and m[b] != 9*m[a]
                if m[a] == m[b]:
                    ties.append((uid, r["group"], shift, a, b))
            order = sorted(range(4), key=lambda j: -weights[j])
            w = tuple(Q(weights[j], m[ROOT]) for j in order)
            outputs = Counter(tuple(q[i] for i in order) for q in laws(m))
            union = {i for q in outputs for i, v in enumerate(q) if v}
            k = len(union)
            assert union == set(range(k))
            panels[r["model"], r["task"], k] += 1
            missing[k] += sum(n for q, n in outputs.items() if not all(q[:k]))
            if k == 1:
                assert outputs == {(1, 0, 0, 0): 26}
            elif k == 4:
                assert w in outputs
            else:
                rows.append(interior(outputs, w, k, uid))
    assert sum(panels.values()) == 5120 and len(rows) == 539
    assert [sum(v for (_, _, j), v in panels.items() if j == k) for k in range(1, 5)] == [
        2986, 368, 171, 1595]
    assert missing == {1: 0, 2: 66, 3: 1550, 4: 27943}
    assert len(ties) == 1 and ties[0][1:] == ("AGNews-test-653", 3, 2, 4)
    print("Model   Task      k=1   k=2   k=3   k=4")
    for model, task in sorted({(a, b) for a, b, _ in panels}):
        print(f"{model:7} {task:8}", *(f"{panels[model, task, k]:5}" for k in range(1, 5)))
    print("Incomplete counts for k = 1 to 4 are", *(missing[k] for k in range(1, 5)))
    print("None of 128,000 pairs of disjoint blocks has a 9:1 mass ratio.")
    print("Only tie at", ties[0][0], "AGNews-test-653 rotation 3, printed A and B.")
    print("Interior sample of 539 pairs. Strict improvements 539.")
    counts = Counter(r["k"] for r in rows if r["m2_gap"][1] == 0)
    assert counts == {2: 368, 3: 2}
    print("Contraction optimal on 368 of 368 with k=2 and 2 of 171 with k=3.")
    print("Rational enclosures certify each rounded value below. All KL values in nats.")
    for m, method in enumerate(("m1", "m2"), 1):
        factor = tuple((9*m+1)*v for v in log_interval(Q(9*m+1, 9*m)))
        print(method, "sharp factor", display(factor, 4, ref["constants"][method]["factor"]))
        for field in ("ratio", "gap"):
            key = method + "_" + field
            mid = tuple(median(r[key][i] for r in rows) for i in (0, 1))
            target = ref["interior"][method]["median_" + field]
            print(key, "median", display(mid, 4 if field == "ratio" else 6, target), display(mid, 12, target))
            peak = max(rows, key=lambda r: r[key][0])
            assert peak[key][0] > max(r[key][1] for r in rows if r is not peak)
            old = ref["extrema"][key]
            assert peak["id"] == old["id"] and peak["k"] == old["k"]
            print("  Maximum at", peak["id"], "k =", peak["k"])
            for name, target, digits in (("optimum", old["J_star"], 6), (method, old[method]["J"], 6),
                                         ("ratio", old[method]["ratio"], 4), ("gap", old[method]["gap"], 6)):
                interval = peak[method + "_" + name if name in ("ratio", "gap") else name]
                print(" ", name, display(interval, digits, target), display(interval, 12, target))


if __name__ == "__main__":
    main()
