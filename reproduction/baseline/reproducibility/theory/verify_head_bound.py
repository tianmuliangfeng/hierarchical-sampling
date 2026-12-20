"""Exact rational verification of the dimension-free effective-head theorem and Pass@m crossover."""
import argparse
import json
import random
from fractions import Fraction
from pathlib import Path

from verify_theorems import exact_decoder, expected, explicit_trees, make_rank_tree


def cutoff_k(weights, p):
    rem = sum(weights)
    for i, w in enumerate(weights, start=1):
        if w >= p * rem:
            return i
        rem -= w
    return len(weights)


def decode_tree_direct(tree, weights, p):
    """Exact Fraction hierarchical top-p decoder on nested tuple trees (leaves are 0-based ints).
    Runs in O(nodes) time so it scales to arbitrary d (e.g. d=25, 100)."""
    def node_info(node):
        if isinstance(node, int):
            return weights[node], node
        m = 0
        mn = 10**9
        for ch in node:
            cm, cmn = node_info(ch)
            m += cm
            if cmn < mn:
                mn = cmn
        return m, mn

    out = {}
    def walk(node, reach):
        if isinstance(node, int):
            out[node] = out.get(node, Fraction(0)) + reach
            return
        infos = [(node_info(ch), ch) for ch in node]
        total_m = sum(im for (im, _), _ in infos)
        # Sort by decreasing mass, ties by smallest descendant leaf index
        infos.sort(key=lambda x: (-x[0][0], x[0][1]))
        kept = []
        kept_m = 0
        thresh = p * total_m
        for (cm, _), ch in infos:
            kept.append((cm, ch))
            kept_m += cm
            if kept_m >= thresh:
                break
        for cm, ch in kept:
            walk(ch, reach * Fraction(cm, kept_m))

    walk(tree, Fraction(1))
    return out


def make_rank_tuple(d):
    cur = d - 1
    for i in range(d - 2, -1, -1):
        cur = (i, cur)
    return cur


def isolate_j_tuple(d, j):
    rest = [i for i in range(d) if i != j]
    cur = rest[-1]
    for leaf in reversed(rest[:-1]):
        cur = (leaf, cur)
    return (j, cur)


def random_tuple_tree(leaves, rng):
    if len(leaves) == 1:
        return leaves[0]
    k = rng.randint(2, min(4, len(leaves)))
    shuffled = list(leaves)
    rng.shuffle(shuffled)
    buckets = [[shuffled[i]] for i in range(k)]
    for x in shuffled[k:]:
        buckets[rng.randrange(k)].append(x)
    return tuple(random_tuple_tree(b, rng) for b in buckets)


def hinge_expected(law, weights, knot):
    total = sum(weights)
    return sum(prob * max(Fraction(0), Fraction(weights[i], total) - knot) for i, prob in law.items())


def main():
    rng = random.Random(202705)
    report = {}

    # 1. Exhaustive all-236-trees check for d=5 at p=3/4 (d=5 > 1/(1-p)=4, but k <= 3 < 4 - 1/3)
    p34 = Fraction(3, 4)
    trees5 = explicit_trees((1 << 5) - 1)
    assert len(trees5) == 236
    rank5 = make_rank_tree(5)
    d5_checked = d5_pairs = d5_strict_subset = d5_violations = 0
    for w1 in range(4, 11):
        for w2 in range(3, w1 + 1):
            for w3 in range(3, w2 + 1):
                for w4 in range(1, min(w3, 2) + 1):
                    for w5 in range(1, w4 + 1):
                        weights = (w1, w2, w3, w4, w5)
                        k = cutoff_k(weights, p34)
                        if k >= Fraction(1, 1 - p34) - Fraction(1 - p34, p34):
                            continue
                        d5_checked += 1
                        decode, _, _ = exact_decoder(weights, p34)
                        r_law, _ = decode(rank5)
                        r_lin = expected(r_law, weights)
                        total = sum(weights)
                        knots = [Fraction(0)] + sorted({Fraction(w, total) for w in weights[:k]})
                        r_hinges = [hinge_expected(r_law, weights, t) for t in knots]
                        assert set(r_law.keys()) == set(range(k))
                        for tree in trees5:
                            d5_pairs += 1
                            f_law, _ = decode(tree)
                            if not set(f_law.keys()) <= set(r_law.keys()):
                                d5_violations += 1
                            f_lin = expected(f_law, weights)
                            if f_lin < r_lin:
                                d5_violations += 1
                            if set(f_law.keys()) < set(r_law.keys()):
                                d5_strict_subset += 1
                                if not (f_lin > r_lin):
                                    d5_violations += 1
                            for idx, t in enumerate(knots):
                                if hinge_expected(f_law, weights, t) < r_hinges[idx]:
                                    d5_violations += 1
                        decode.cache_clear()
    report["exhaustive_d5_p34_k_le_3"] = {
        "menus": d5_checked,
        "tree_menu_pairs": d5_pairs,
        "strict_subset_pairs": d5_strict_subset,
        "violations": d5_violations,
    }
    assert d5_violations == 0

    # 2. Large-d (d=12, 25, 100) exact rational checks at p=9/10 with k <= 9 < 10 - 1/9
    p90 = Fraction(9, 10)
    large_d_stats = {}
    for d in (12, 25, 100):
        rank_d = make_rank_tuple(d)
        flat_d = tuple(range(d))
        checked = pairs = strict_sub = violations = crossover_ok = 0
        for _ in range(80):
            k_target = rng.randint(2, 9)
            head = sorted([rng.randint(100, 300) for _ in range(k_target)], reverse=True)
            a = head[-1]
            max_tail = a // 9
            tail_n = d - k_target
            raw_tail = [rng.randint(1, 20) for _ in range(tail_n)]
            scale = sum(raw_tail)
            head_scaled = [h * scale for h in head]
            tail_scaled = sorted([t * max_tail for t in raw_tail], reverse=True)
            weights = tuple(head_scaled + tail_scaled)
            k = cutoff_k(weights, p90)
            if not (k < Fraction(1, 1 - p90) - Fraction(1 - p90, p90)):
                continue
            checked += 1
            r_law = decode_tree_direct(rank_d, weights, p90)
            r_lin = expected(r_law, weights)
            total = sum(weights)
            knots = [Fraction(0)] + sorted({Fraction(w, total) for w in weights[:k]})
            r_hinges = [hinge_expected(r_law, weights, t) for t in knots]
            assert set(r_law.keys()) == set(range(k))
            test_trees = [flat_d] + [isolate_j_tuple(d, j) for j in range(min(d, 10))]
            test_trees += [random_tuple_tree(list(range(d)), rng) for _ in range(25)]
            for tree in test_trees:
                pairs += 1
                f_law = decode_tree_direct(tree, weights, p90)
                if not set(f_law.keys()) <= set(r_law.keys()):
                    violations += 1
                f_lin = expected(f_law, weights)
                if f_lin < r_lin:
                    violations += 1
                if set(f_law.keys()) < set(r_law.keys()):
                    strict_sub += 1
                    if not (f_lin > r_lin):
                        violations += 1
                    r_cov_mass = sum(weights[i] for i in r_law)
                    f_cov_mass = sum(weights[i] for i in f_law)
                    if r_cov_mass > f_cov_mass:
                        crossover_ok += 1
                    else:
                        violations += 1
                for idx, t in enumerate(knots):
                    if hinge_expected(f_law, weights, t) < r_hinges[idx]:
                        violations += 1
        assert violations == 0
        large_d_stats[f"d={d}_p=9/10"] = {
            "menus": checked,
            "tree_menu_pairs": pairs,
            "strict_subset_pairs": strict_sub,
            "crossover_verified": crossover_ok,
            "violations": violations,
        }
    report["large_d_p90_k_le_9"] = large_d_stats

    # 3. Sharpness witness right above the head-size bound: p=9/10, k=10 (d=11 with tiny tail D > 0)
    w_sharp = (1002, 1001) + (1000,) * 8 + (111,)
    assert cutoff_k(w_sharp, p90) == 10
    r_law = decode_tree_direct(make_rank_tuple(11), w_sharp, p90)
    f_law = decode_tree_direct(isolate_j_tuple(11, 1), w_sharp, p90)
    report["sharpness_p90_k10_d11"] = {
        "weights": list(w_sharp),
        "k": 10,
        "rank_drops_leaf1": 0 not in r_law,
        "iso2_keeps_leaf1": 0 in f_law,
        "rank_support_size": len(r_law),
    }

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("head_bound_verification.json"))
    out = parser.parse_args().output
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
