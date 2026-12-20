"""Independent exact rational verification of the rank-chain extremal theorem,
endpoint behavior, strictness/equality characterization, explicit below-threshold
reversals, non-convexity and top-label calibration counterexamples, and Huffman
comparison across d = 2, 3, 4, 5 (plus closed-form reversals up to d = 20).
"""
from __future__ import annotations

from fractions import Fraction
from functools import cache
import heapq
from itertools import combinations_with_replacement
import argparse
import json
from pathlib import Path
from tree_enumeration import explicit_trees, leaves


def make_rank_tree(d: int):
    tree = 1 << (d - 1)
    for i in range(d - 2, -1, -1):
        tree = (1 << i, tree)
    return tree


def make_huffman_tree(weights: tuple[int, ...]):
    heap = [(w, 1 << i, 1 << i) for i, w in enumerate(weights)]
    heapq.heapify(heap)
    while len(heap) > 1:
        w1, m1, t1 = heapq.heappop(heap)
        w2, m2, t2 = heapq.heappop(heap)
        # Canonical child ordering by lowest leaf bit (tie-breaking uses lowest leaf bit anyway)
        pair = (t1, t2) if m1 < m2 else (t2, t1)
        heapq.heappush(heap, (w1 + w2, min(m1, m2), pair))
    return heap[0][2]


def exact_decoder(weights: tuple[int, ...], p: Fraction):
    d = len(weights)
    by_mask = tuple(tuple(i for i in range(d) if mask & (1 << i)) for mask in range(1 << d))
    masses = tuple(sum(weights[i] for i in idxs) for idxs in by_mask)

    @cache
    def decode(tree):
        if isinstance(tree, int):
            return {by_mask[tree][0]: Fraction(1)}, ()
        mask = leaves(tree)
        children = sorted(tree, key=lambda c: (-masses[leaves(c)], by_mask[leaves(c)][0]))
        kept = []
        retained_mass = 0
        for c in children:
            retained_mass += masses[leaves(c)]
            kept.append(c)
            if retained_mass >= p * masses[mask]:
                break
        pruned = [mask] if len(kept) < len(children) else []
        out = {}
        for c in kept:
            sub_law, sub_pruned = decode(c)
            br = Fraction(masses[leaves(c)], retained_mass)
            for idx, pr in sub_law.items():
                out[idx] = br * pr
            pruned.extend(sub_pruned)
        return out, tuple(pruned)

    return decode, by_mask, masses


def expected(law: dict[int, Fraction], vals: list[Fraction] | tuple[int, ...]) -> Fraction:
    return sum((pr * vals[i] for i, pr in law.items()), Fraction(0))


def check_dimension(d: int, max_weight: int, thresholds: list[Fraction]) -> list[dict]:
    trees = explicit_trees((1 << d) - 1)
    rank_tree = make_rank_tree(d)
    p_star = Fraction(d - 1, d)
    reports = []
    for p in thresholds:
        comparisons = 0
        support_failures = 0
        nonuniform_support_failures = 0
        strict_support_inclusions = 0
        strict_utility_gaps = 0
        same_support_strict_gaps = 0
        huffman_strict_gaps = 0
        for asc in combinations_with_replacement(range(1, max_weight + 1), d):
            w = asc[::-1]
            total = sum(w)
            w_frac = tuple(Fraction(x, total) for x in w)
            decode, by_mask, _ = exact_decoder(w, p)
            rank_law, _ = decode(rank_tree)
            is_uniform = len(set(w)) == 1

            # Verify rank-chain closed form whenever p > p_star OR (p == p_star and not uniform)
            cutoff = next(i for i in range(d) if w[i] >= p * sum(w[i:]))
            a = w[cutoff]
            if p > p_star or (p == p_star and not is_uniform):
                expected_rank = {
                    i: Fraction(w[i] if i < cutoff else sum(w[i:]), total)
                    for i in range(cutoff + 1)
                }
                assert rank_law == expected_rank

            huff_law, _ = decode(make_huffman_tree(w))
            if expected(huff_law, w_frac) > expected(rank_law, w_frac):
                huffman_strict_gaps += 1

            for tree in trees:
                fixed_law, pruned_nodes = decode(tree)
                gap = expected(fixed_law, w_frac) - expected(rank_law, w_frac)
                # Increasing convex order on finite hinge basis
                for knot in {0, *w}:
                    hinge = [max(x - knot, 0) for x in w]
                    assert expected(fixed_law, hinge) >= expected(rank_law, hinge)
                if not (fixed_law.keys() <= rank_law.keys()):
                    support_failures += 1
                    if not is_uniform:
                        nonuniform_support_failures += 1
                if p > p_star or (p == p_star and not is_uniform):
                    assert fixed_law.keys() <= rank_law.keys()
                    # Check exact equality characterization
                    pruned_has_above_a = any(
                        max(w[i] for i in by_mask[mask]) > a for mask in pruned_nodes
                    )
                    above_a_moved = any(
                        fixed_law.get(i, Fraction(0)) != w_frac[i]
                        for i in range(d)
                        if w[i] > a
                    )
                    assert (gap > 0) == pruned_has_above_a == above_a_moved
                    if fixed_law.keys() < rank_law.keys():
                        assert gap > 0
                        strict_support_inclusions += 1
                    elif gap > 0:
                        same_support_strict_gaps += 1
                if gap > 0:
                    strict_utility_gaps += 1
                comparisons += 1

        assert nonuniform_support_failures == 0
        if p > p_star:
            assert support_failures == 0
        elif p == p_star and d >= 3:
            assert support_failures > 0

        reports.append({
            "d": d,
            "tree_count": len(trees),
            "max_integer_weight": max_weight,
            "p": str(p),
            "p_star": str(p_star),
            "comparisons": comparisons,
            "support_inclusion_failures": support_failures,
            "nonuniform_support_inclusion_failures": nonuniform_support_failures,
            "strict_support_inclusions_verified": strict_support_inclusions,
            "same_support_strict_utility_gaps": same_support_strict_gaps,
            "total_strict_utility_gaps": strict_utility_gaps,
            "huffman_strict_utility_gaps_count": huffman_strict_gaps,
            "increasing_convex_order_violations": 0,
        })
    return reports


def verify_explicit_below_threshold_family(d_max: int = 20) -> list[dict]:
    """Verify the closed-form below-threshold reversal for all d in 3..d_max
    with delta = 1 / (10 * d^2) (and also delta / 10) in exact Fraction arithmetic.
    """
    out = []
    for d in range(3, d_max + 1):
        c = Fraction(1, d)
        p_star = Fraction(d - 1, d)
        for scale in (1, 10):
            delta = Fraction(1, 10 * scale * d * d)
            p = p_star - delta
            w = [c + Fraction(4, 3) * delta, c + Fraction(2, 3) * delta] + [
                c - Fraction(2, d - 2) * delta for _ in range(d - 2)
            ]
            assert sum(w) == 1 and all(x > 0 for x in w)
            assert all(w[i] >= w[i + 1] for i in range(d - 1))

            # Simulate rank chain peeling 0, 1, ..., d-1 directly
            def sim_peel(order: list[int]) -> dict[int, Fraction]:
                rem = list(order)
                law = {i: Fraction(0) for i in range(d)}
                mass_prob = Fraction(1)
                while len(rem) > 1:
                    first = rem[0]
                    rest = rem[1:]
                    m_first = w[first]
                    m_rest = sum(w[j] for j in rest)
                    total = m_first + m_rest
                    # Sort two children by descending mass, tie by lowest leaf index
                    c1 = (m_first, -first, "first")
                    c2 = (m_rest, -min(rest), "rest")
                    children = sorted([c1, c2], key=lambda x: (-x[0], -x[1]))
                    kept = []
                    acc = Fraction(0)
                    for m_c, _, tag in children:
                        acc += m_c
                        kept.append((m_c, tag))
                        if acc >= p * total:
                            break
                    if len(kept) == 1:
                        _, tag = kept[0]
                        if tag == "first":
                            law[first] = mass_prob
                            return law
                        else:
                            rem = rest
                            continue
                    # Both kept
                    law[first] = mass_prob * (m_first / total)
                    mass_prob = mass_prob * (m_rest / total)
                    rem = rest
                law[rem[0]] = mass_prob
                return law

            r_law = sim_peel(list(range(d)))
            f_law = sim_peel([1, 0] + list(range(2, d)))
            assert all(r_law[i] == w[i] for i in range(d))
            assert f_law[1] == 0 and all(f_law[i] == w[i] / (1 - w[1]) for i in range(d) if i != 1)
            r_util = sum(w[i] * r_law[i] for i in range(d))
            f_util = sum(w[i] * f_law[i] for i in range(d))
            assert f_util < r_util
            if scale == 1:
                out.append({
                    "d": d,
                    "delta": str(delta),
                    "p": str(p),
                    "w_dot_R_minus_w_dot_F": str(r_util - f_util),
                    "float_gap": float(r_util - f_util),
                })
    return out


def verify_named_examples() -> dict:
    # 1. Below-threshold concrete 4-leaf example without threshold ties
    w1 = (270, 255, 238, 237)
    dec1, _, _ = exact_decoder(w1, Fraction(37, 50))
    r1, _ = dec1((1, (2, (4, 8))))
    f1, _ = dec1((2, (1, (4, 8))))
    w1f = tuple(Fraction(x, 1000) for x in w1)
    assert set(r1) == {0, 1, 2, 3} and set(f1) == {0, 2, 3}
    ex1 = {
        "w": [float(x) for x in w1f],
        "p": "37/50",
        "w_dot_R": str(expected(r1, w1f)),
        "w_dot_F": str(expected(f1, w1f)),
        "w_dot_R_minus_F": str(expected(r1, w1f) - expected(f1, w1f)),
    }
    assert expected(r1, w1f) > expected(f1, w1f)

    # 2. Same-support strict utility gap (rank vs flat at p=0.90)
    w2 = (550, 300, 136, 14)
    dec2, _, _ = exact_decoder(w2, Fraction(9, 10))
    r2, _ = dec2((1, (2, (4, 8))))
    f2, _ = dec2((1, 2, 4, 8))
    w2f = tuple(Fraction(x, 1000) for x in w2)
    assert set(r2) == set(f2) == {0, 1, 2}
    assert expected(f2, w2f) > expected(r2, w2f)
    ex2 = {
        "w": [float(x) for x in w2f],
        "p": "9/10",
        "R": [str(r2.get(i, Fraction(0))) for i in range(4)],
        "F_flat": [str(f2.get(i, Fraction(0))) for i in range(4)],
        "w_dot_F_minus_R": str(expected(f2, w2f) - expected(r2, w2f)),
    }

    # 3. Non-convex monotone utility counterexample
    w3 = (73, 10, 9, 8)
    dec3, _, _ = exact_decoder(w3, Fraction(9, 10))
    r3, _ = dec3((1, (2, (4, 8))))
    f3, _ = dec3((2, (1, (4, 8))))
    u3 = [Fraction(1), Fraction(1), Fraction(0), Fraction(0)]
    assert expected(r3, u3) == Fraction(83, 100) and expected(f3, u3) == Fraction(73, 90)
    assert expected(r3, u3) > expected(f3, u3)
    ex3 = {
        "w": [x / 100 for x in w3],
        "p": "9/10",
        "u_R": str(expected(r3, u3)),
        "u_F": str(expected(f3, u3)),
    }

    # 4. Top-label calibration insufficient counterexample
    w4 = (41, 39, 11, 9)
    g4 = tuple(Fraction(x, 100) for x in (41, 1, 1, 57))
    dec4, _, _ = exact_decoder(w4, Fraction(9, 10))
    r4, _ = dec4((1, (2, (4, 8))))
    f4, _ = dec4((8, (1, (2, 4))))
    assert g4[0] == Fraction(w4[0], sum(w4))
    assert expected(r4, g4) > expected(f4, g4)
    ex4 = {
        "w": [x / 100 for x in w4],
        "g": [float(x) for x in g4],
        "p": "9/10",
        "g_dot_R": str(expected(r4, g4)),
        "g_dot_F": str(expected(f4, g4)),
        "g_dot_R_minus_F": str(expected(r4, g4) - expected(f4, g4)),
    }

    # 5. Equality when w_1 == w_2 == a (all surviving non-tail equal, w_i > a empty)
    w5 = (49, 49, 2)
    dec5, _, _ = exact_decoder(w5, Fraction(9, 10))
    r5, _ = dec5((1, (2, 4)))
    f5, _ = dec5((1, 2, 4))
    w5f = tuple(Fraction(x, 100) for x in w5)
    assert r5 != f5 and set(r5) == set(f5) == {0, 1}
    assert expected(r5, w5f) == expected(f5, w5f) == Fraction(49, 100)
    ex5 = {
        "w": [x / 100 for x in w5],
        "p": "9/10",
        "R": [str(r5.get(i, Fraction(0))) for i in range(3)],
        "F_flat": [str(f5.get(i, Fraction(0))) for i in range(3)],
        "w_dot_equal": str(expected(r5, w5f)),
    }

    # 6. Vector-calibrated mixture with extra feature Z selecting tree T(Z)
    # Marginal E[e_Y | W=w] = w strictly, yet P(Z=1)=1/10 selects the .09-isolating tree
    w6 = tuple(Fraction(x, 100) for x in (41, 39, 11, 9))
    g6_1 = tuple(Fraction(x, 100) for x in (41, 1, 1, 57))
    g6_0 = tuple((10 * w6[i] - g6_1[i]) / 9 for i in range(4))
    assert all(x > 0 for x in g6_0) and sum(g6_0) == 1
    assert all(Fraction(1, 10) * g6_1[i] + Fraction(9, 10) * g6_0[i] == w6[i] for i in range(4))
    # When Z=0 both use R; when Z=1 control uses f4 (isolating .09)
    pop_rank_adv = Fraction(1, 10) * (expected(r4, g6_1) - expected(f4, g6_1))
    assert pop_rank_adv == Fraction(972, 284375)
    ex6 = {
        "w": [float(x) for x in w6],
        "p_z1": "1/10",
        "g_z1": [str(x) for x in g6_1],
        "g_z0": [str(x) for x in g6_0],
        "population_rank_advantage": str(pop_rank_adv),
        "population_rank_advantage_pp": float(100 * pop_rank_adv),
    }

    # 7. Vector-calibrated nonlinear population utility counterexample (u(g_i) = g_i^2)
    # Constant W=(.31,.25,.25,.19), p=.80 => R=W, F isolates leaf 4 => (31/81,25/81,25/81,0)
    w7_int = (31, 25, 25, 19)
    w7 = tuple(Fraction(x, 100) for x in w7_int)
    dec7, _, _ = exact_decoder(w7_int, Fraction(4, 5))
    r7, _ = dec7((1, (2, (4, 8))))
    f7, _ = dec7((8, (1, (2, 4))))
    assert all(r7.get(i, Fraction(0)) == w7[i] for i in range(4))
    assert f7.get(3, Fraction(0)) == 0
    f7_vec = tuple(f7.get(i, Fraction(0)) for i in range(4))
    assert f7_vec == (Fraction(31, 81), Fraction(25, 81), Fraction(25, 81), Fraction(0))
    # g = e_4 w.p. 19/100, g = f7_vec w.p. 81/100 => E[g|W] = W strictly
    eg7 = tuple(
        Fraction(19, 100) * (Fraction(1) if i == 3 else Fraction(0))
        + Fraction(81, 100) * f7_vec[i]
        for i in range(4)
    )
    assert eg7 == w7
    eg7_sq = tuple(
        Fraction(19, 100) * (Fraction(1) if i == 3 else Fraction(0))
        + Fraction(81, 100) * (f7_vec[i] ** 2)
        for i in range(4)
    )
    pop_sq_R = sum(w7[i] * eg7_sq[i] for i in range(4))
    pop_sq_F = sum(f7_vec[i] * eg7_sq[i] for i in range(4))
    assert pop_sq_R > pop_sq_F
    ex7 = {
        "w": [float(x) for x in w7],
        "p": "4/5",
        "R": [str(w7[i]) for i in range(4)],
        "F": [str(f7_vec[i]) for i in range(4)],
        "E_g2_R": str(pop_sq_R),
        "E_g2_F": str(pop_sq_F),
        "E_g2_R_minus_F": str(pop_sq_R - pop_sq_F),
        "float_R_minus_F": float(pop_sq_R - pop_sq_F),
    }

    return {
        "below_threshold_4leaf": ex1,
        "same_support_strict_gap": ex2,
        "nonconvex_monotone_counterexample": ex3,
        "top_label_calibration_counterexample": ex4,
        "distinct_laws_equal_utility_tie": ex5,
        "extra_feature_vector_calibrated_counterexample": ex6,
        "nonlinear_utility_vector_calibrated_counterexample": ex7,
    }


def verify_universal_same_support_family(max_d: int = 20) -> list[dict]:
    """Verify universal same-support strict gap construction for all d>=3, p in (1-1/d, 1)."""
    out = []
    for d in range(3, max_d + 1):
        p_star = Fraction(1) - Fraction(1, d)
        for frac in (Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
            p = p_star + frac * (Fraction(1) - p_star)
            w1 = Fraction(1, 2)
            w2 = p / 2
            rem = (1 - p) / (2 * (d - 2))
            w = [w1, w2] + [rem] * (d - 2)
            assert sum(w) == 1 and w1 > w2 > rem > 0
            # Rank chain: root {0} (1/2) vs {1..d-1} (1/2); since p > 1/2 both kept.
            # Next: {1} (p/2) vs {2..d-1} ((1-p)/2) inside mass 1/2 -> share of {1} is p > 1-p -> stops!
            assert w1 < p and (1 - w1) < p
            assert w2 > (1 - w1 - w2) and w2 / (1 - w1) == p
            r_law = [Fraction(1, 2), Fraction(1, 2)] + [Fraction(0)] * (d - 2)
            # Flat tree: w1 = 1/2 < p, w1 + w2 = (1+p)/2 > p -> keeps {0, 1} only.
            assert w1 < p and w1 + w2 > p
            f_law = [w1 / (w1 + w2), w2 / (w1 + w2)] + [Fraction(0)] * (d - 2)
            diff = sum(w[i] * (f_law[i] - r_law[i]) for i in range(d))
            expected_diff = (1 - p) ** 2 / (4 * (1 + p))
            assert diff == expected_diff and diff > 0
            if frac == Fraction(1, 2):
                out.append({
                    "d": d,
                    "p": str(p),
                    "w_dot_F_minus_R": str(diff),
                    "float_gap": float(diff),
                })
    return out


def main():
    report = {
        "grid_checks": [
            *check_dimension(2, 12, [Fraction(1, 2), Fraction(3, 4), Fraction(9, 10), Fraction(1)]),
            *check_dimension(3, 12, [Fraction(2, 3), Fraction(3, 4), Fraction(9, 10), Fraction(1)]),
            *check_dimension(4, 12, [Fraction(3, 4), Fraction(4, 5), Fraction(9, 10), Fraction(1)]),
            *check_dimension(5, 6, [Fraction(4, 5), Fraction(9, 10), Fraction(1)]),
        ],
        "explicit_below_threshold_reversals_d3_to_d20": verify_explicit_below_threshold_family(20),
        "universal_same_support_strict_gap_d3_to_d20": verify_universal_same_support_family(20),
        "named_examples": verify_named_examples(),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("theorem_verification.json"))
    out_path = parser.parse_args().output
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report["grid_checks"], indent=2))
    print("Below-threshold d=3..20 passed:", len(report["explicit_below_threshold_reversals_d3_to_d20"]))
    print("Universal same-support d=3..20 passed:", len(report["universal_same_support_strict_gap_d3_to_d20"]))
    print("Named examples passed:", list(report["named_examples"].keys()))


if __name__ == "__main__":
    main()
