"""Verify per-prompt Huffman equivalence with the probability-rank chain.

1. Exact Fraction check across all 5,120 CPU held-out renders (Qwen2.5-1.5B: 2,560;
   LFM2.5-1.2B: 2,560) and 5,120 GPU held-out renders from the frozen held-out study,
   using the study evaluator’s exact binary64 integer weights,
   Belebele printed coordinates, AG News semantic coordinates, and splits.
2. Exact Fraction integer-grid check for d in {3, 4, 5, 6} at p > 1 - 1/d
   (and non-uniform weights at p = 1 - 1/d), testing both min-index and max-index
   Huffman equal-weight tie rules.
"""
from __future__ import annotations

import argparse
import heapq
import itertools
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import heldout_study as study
import tree_evaluation as ev


def leaves_of(node) -> list[int]:
    if isinstance(node, int):
        return [node]
    out = []
    for c in node:
        out.extend(leaves_of(c))
    return out


def build_huffman_tree(weights: list[Fraction], tie_mode: str = "min_index"):
    """Build standard binary Huffman tree using exact Fraction weights.

    tie_mode controls equal-weight heap ties via each subtree's minimum
    descendant index: 'min_index' prefers the smaller minimum descendant index,
    while 'max_index' prefers the larger minimum descendant index. Local
    decoding (decode_tree_exact) always uses ascending minimum-descendant ties.
    """
    heap = []
    counter = 0
    for i, w in enumerate(weights):
        tie_key = i if tie_mode == "min_index" else -i
        heapq.heappush(heap, (w, tie_key, counter, i))
        counter += 1
    while len(heap) > 1:
        w1, _, _, n1 = heapq.heappop(heap)
        w2, _, _, n2 = heapq.heappop(heap)
        merged = (n1, n2)
        min_leaf = min(leaves_of(merged))
        tie_key = min_leaf if tie_mode == "min_index" else -min_leaf
        heapq.heappush(heap, (w1 + w2, tie_key, counter, merged))
        counter += 1
    return heap[0][3]


def build_rank_chain(weights: list[Fraction]):
    """Sort indices by descending weight (tie by ascending index) and peel recursively."""
    order = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    node = order[-1]
    for i in reversed(order[:-1]):
        node = (i, node)
    return node


def decode_tree_exact(tree, weights: list[Fraction], p: Fraction) -> list[Fraction]:
    """Exact Fraction tree-local top-p decoder (descending mass, ascending min-leaf tie)."""
    d = len(weights)
    probs = [Fraction(0)] * d

    def rec(node, mass_in: Fraction):
        if isinstance(node, int):
            probs[node] = mass_in
            return
        c_info = []
        for c in node:
            ls = leaves_of(c)
            m = sum(weights[i] for i in ls)
            c_info.append((m, min(ls), c))
        c_info.sort(key=lambda x: (-x[0], x[1]))
        total = sum(x[0] for x in c_info)
        target = p * total
        kept = []
        cum = Fraction(0)
        for m, ml, c in c_info:
            kept.append((m, c))
            cum += m
            if cum >= target:
                break
        for m, c in kept:
            rec(c, mass_in * (m / cum))

    rec(tree, Fraction(1))
    assert sum(probs) == 1
    return probs


def weight_law(probs: list[Fraction], weights: list[Fraction]) -> dict[Fraction, Fraction]:
    """Pushforward distribution of original weight w_I under I ~ probs."""
    out: dict[Fraction, Fraction] = {}
    for pr, w in zip(probs, weights):
        if pr > 0:
            out[w] = out.get(w, Fraction(0)) + pr
    return out


def check_heldout_backend(backend: str, prompts: dict) -> dict:
    p = Fraction(9, 10)
    summary = {
        "backend": backend,
        "models": {},
        "total_heldout": 0,
        "total_exact_match_min_tie": 0,
        "total_exact_match_max_tie": 0,
    }
    for short in study.MODELS:
        rows, _ = study.score_rows(short, backend, prompts)
        heldout_total = 0
        exact_match_min = 0
        exact_match_max = 0
        weight_law_match = 0
        support_match = 0
        tied_weight_prompts = 0
        for task, (_, coord, _, _) in study.TASKS.items():
            for rec in rows:
                if rec["task"] != task or rec["split"] != "test":
                    continue
                heldout_total += 1
                w_arr = np.asarray(rec["probabilities"], dtype=np.float64)
                if coord == "semantic":
                    perm = np.asarray(rec["slot_to_semantic"], dtype=int)
                    w_arr = w_arr[np.argsort(perm)]
                ints = tuple(ev.integer_weights(w_arr))
                tot = sum(ints)
                weights = [Fraction(x, tot) for x in ints]
                if len(set(weights)) < len(weights):
                    tied_weight_prompts += 1

                r_law = decode_tree_exact(build_rank_chain(weights), weights, p)
                h_law_min = decode_tree_exact(build_huffman_tree(weights, "min_index"), weights, p)
                h_law_max = decode_tree_exact(build_huffman_tree(weights, "max_index"), weights, p)

                r_supp = {i for i, v in enumerate(r_law) if v > 0}
                hm_supp = {i for i, v in enumerate(h_law_min) if v > 0}
                hx_supp = {i for i, v in enumerate(h_law_max) if v > 0}
                if r_supp == hm_supp == hx_supp:
                    support_match += 1
                if weight_law(r_law, weights) == weight_law(h_law_min, weights) == weight_law(h_law_max, weights):
                    weight_law_match += 1
                if r_law == h_law_min:
                    exact_match_min += 1
                if r_law == h_law_max:
                    exact_match_max += 1
        assert support_match == heldout_total
        assert weight_law_match == heldout_total
        summary["models"][short] = {
            "heldout_renders": heldout_total,
            "support_match": support_match,
            "weight_law_match": weight_law_match,
            "exact_vector_match_min_tie": exact_match_min,
            "exact_vector_match_max_tie": exact_match_max,
            "prompts_with_any_weight_tie": tied_weight_prompts,
        }
        summary["total_heldout"] += heldout_total
        summary["total_exact_match_min_tie"] += exact_match_min
        summary["total_exact_match_max_tie"] += exact_match_max
    return summary


def check_integer_grids() -> dict:
    grid_configs = [
        (3, 12, [Fraction(2, 3), Fraction(3, 4), Fraction(9, 10), Fraction(1)]),
        (4, 10, [Fraction(3, 4), Fraction(4, 5), Fraction(9, 10), Fraction(1)]),
        (5, 7, [Fraction(4, 5), Fraction(9, 10), Fraction(1)]),
        (6, 5, [Fraction(5, 6), Fraction(9, 10), Fraction(1)]),
    ]
    results = []
    total_above = 0
    total_above_tied_diff = 0
    total_endpoint_nonunif = 0
    total_endpoint_tied_diff = 0
    total_changed_entries = 0
    total_non_boundary_changed_entries = 0
    for d, max_w, ps in grid_configs:
        p_star = Fraction(1) - Fraction(1, d)
        vectors = [tuple(reversed(v)) for v in itertools.combinations_with_replacement(range(1, max_w + 1), d)]
        for p in ps:
            checked = 0
            supp_fail = 0
            wlaw_fail = 0
            vec_diff_unique_a = 0
            vec_diff_tied_a = 0
            changed_entries_at_a = 0
            non_boundary_changed_entries = 0
            for vec in vectors:
                if p == p_star and len(set(vec)) == 1:
                    continue
                s = sum(vec)
                weights = [Fraction(x, s) for x in vec]
                r_law = decode_tree_exact(build_rank_chain(weights), weights, p)
                r_supp = {i for i, v in enumerate(r_law) if v > 0}
                k = max(r_supp)
                a_unique = (k == 0) or (weights[k - 1] > weights[k])
                for tie_mode in ("min_index", "max_index"):
                    h_law = decode_tree_exact(build_huffman_tree(weights, tie_mode), weights, p)
                    h_supp = {i for i, v in enumerate(h_law) if v > 0}
                    checked += 1
                    if h_supp != r_supp:
                        supp_fail += 1
                    if weight_law(h_law, weights) != weight_law(r_law, weights):
                        wlaw_fail += 1
                    if h_law != r_law:
                        changed = [i for i in range(d) if h_law[i] != r_law[i]]
                        assert len(changed) == 2
                        for idx in changed:
                            if weights[idx] == weights[k]:
                                changed_entries_at_a += 1
                            else:
                                non_boundary_changed_entries += 1
                        if a_unique:
                            vec_diff_unique_a += 1
                        else:
                            vec_diff_tied_a += 1
            results.append({
                "d": d,
                "p": str(p),
                "is_endpoint_nonunif": p == p_star,
                "comparisons": checked,
                "support_failures": supp_fail,
                "weight_law_failures": wlaw_fail,
                "vector_diff_unique_boundary": vec_diff_unique_a,
                "vector_diff_tied_boundary": vec_diff_tied_a,
                "changed_entries_at_tied_boundary": changed_entries_at_a,
                "non_boundary_changed_entries": non_boundary_changed_entries,
            })
            if p > p_star:
                total_above += checked
                total_above_tied_diff += vec_diff_tied_a
            else:
                total_endpoint_nonunif += checked
                total_endpoint_tied_diff += vec_diff_tied_a
            total_changed_entries += changed_entries_at_a
            total_non_boundary_changed_entries += non_boundary_changed_entries
            assert (
                supp_fail == 0
                and wlaw_fail == 0
                and vec_diff_unique_a == 0
                and non_boundary_changed_entries == 0
            )
    return {
        "total_above_threshold_comparisons": total_above,
        "total_above_threshold_vector_diffs_tied_boundary": total_above_tied_diff,
        "total_nonuniform_endpoint_comparisons": total_endpoint_nonunif,
        "total_nonuniform_endpoint_vector_diffs_tied_boundary": total_endpoint_tied_diff,
        "total_changed_entries_at_tied_boundary": total_changed_entries,
        "total_non_boundary_changed_entries": total_non_boundary_changed_entries,
        "cells": results,
    }


def main():
    prompts = study.checked_inputs()
    cpu_res = check_heldout_backend("cpu", prompts)
    gpu_res = check_heldout_backend("gpu", prompts)
    grid_res = check_integer_grids()
    out = {"cpu_heldout": cpu_res, "gpu_heldout": gpu_res, "integer_grids": grid_res}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("huffman_verification.json"))
    out_path = parser.parse_args().output
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
