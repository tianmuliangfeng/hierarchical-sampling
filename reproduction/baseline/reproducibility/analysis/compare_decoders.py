"""Supplementary flat top-p control and exact 4-candidate matched-support analysis.

Uses the frozen held-out study inputs, tree selection, coordinates and
10,000 paired source-group bootstrap draws, stratified by topic on AG News.
Writes CPU and GPU results separately to the requested output directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import cache
import hashlib
import json
from pathlib import Path
import numpy as np

import heldout_study as study
import tree_evaluation as ev

BASELINES = Path(__file__).resolve().parents[1] / "results" / "prespecified"

FLOAT_TOL = 1e-14


def exact_decode_tree(ints: tuple[int, ...], tree) -> tuple[Fraction, ...]:
    """Exact rational local top-p (p = 9/10) output law on 4 leaves."""
    masses = [sum(w for k, w in enumerate(ints) if (mask >> k) & 1) for mask in range(16)]

    @cache
    def visit(node) -> tuple[tuple[int, Fraction], ...]:
        if isinstance(node, int):
            return ((node.bit_length() - 1, Fraction(1)),)
        children = sorted(
            node,
            key=lambda s: (-masses[ev.leaves(s)], ev.leaves(s) & -ev.leaves(s)),
        )
        kept = []
        total = 0
        node_mass = masses[ev.leaves(node)]
        for s in children:
            kept.append(s)
            total += masses[ev.leaves(s)]
            if 10 * total >= 9 * node_mass:
                break
        out = []
        for s in kept:
            branch_prob = Fraction(masses[ev.leaves(s)], total)
            for idx, prob in visit(s):
                out.append((idx, branch_prob * prob))
        return tuple(out)

    law = [Fraction(0)] * 4
    for idx, prob in visit(tree):
        law[idx] = prob
    assert sum(law) == 1
    return tuple(law)


def exact_rank_tree(ints: tuple[int, ...]):
    ranks = sorted(range(4), key=lambda i: (-ints[i], i))
    tree = 1 << ranks[-1]
    for i in reversed(ranks[:-1]):
        tree = (1 << i, tree)
    return tree


def exact_row_laws(record: dict, coord: str, control_tree) -> dict:
    """Return exact Fraction laws for rank chain and control tree in coord."""
    w = np.asarray(record["probabilities"], dtype=np.float64)
    perm = np.asarray(record["slot_to_semantic"], dtype=int)
    gold = int(record["gold_slot"])
    if coord == "semantic":
        order = np.argsort(perm)
        w = w[order]
        gold = int(record["gold_semantic"])
    ints = tuple(ev.integer_weights(w))
    total = sum(ints)
    w_exact = tuple(Fraction(x, total) for x in ints)
    rank_law = exact_decode_tree(ints, exact_rank_tree(ints))
    ctrl_law = exact_decode_tree(ints, control_tree)
    # Cross-check against tree_evaluation.py float64 decoded_laws
    q_float = ev.decoded_laws(w)
    ctrl_idx = ev.TREES.index(control_tree)
    for i in range(4):
        assert (rank_law[i] > 0) == bool(q_float[ev.RANK, i] > 0)
        assert (ctrl_law[i] > 0) == bool(q_float[ctrl_idx, i] > 0)
        assert abs(float(rank_law[i]) - float(q_float[ev.RANK, i])) < 1e-15
        assert abs(float(ctrl_law[i]) - float(q_float[ctrl_idx, i])) < 1e-15
    rank_supp = frozenset(i for i in range(4) if rank_law[i] > 0)
    ctrl_supp = frozenset(i for i in range(4) if ctrl_law[i] > 0)
    assert ctrl_supp <= rank_supp, "Theorem violation: ctrl support not subset of rank support"
    delta_gold_exact = rank_law[gold] - ctrl_law[gold]
    cal_ref_exact = sum(w_exact[i] * (rank_law[i] - ctrl_law[i]) for i in range(4))
    assert cal_ref_exact <= 0, "Theorem violation: calibrated reference > 0"
    if ctrl_supp < rank_supp:
        assert cal_ref_exact < 0, "Strictness violation: strict support inclusion without strict utility gap"
    return {
        "gold": gold,
        "w_exact": w_exact,
        "rank_law": rank_law,
        "ctrl_law": ctrl_law,
        "rank_supp": rank_supp,
        "ctrl_supp": ctrl_supp,
        "same_support": rank_supp == ctrl_supp,
        "identical_law": rank_law == ctrl_law,
        "delta_gold_exact": delta_gold_exact,
        "cal_ref_exact": cal_ref_exact,
        "gold_common": (rank_law[gold] > 0) and (ctrl_law[gold] > 0),
        "gold_recovered": (rank_law[gold] > 0) and (ctrl_law[gold] == 0),
        "gold_both_excluded": (rank_law[gold] == 0) and (ctrl_law[gold] == 0),
    }


def ratio_bootstrap_ci(num_draws: np.ndarray, den_draws: np.ndarray) -> dict:
    """Compute percentile 95% CI from paired numerator/denominator draws."""
    empty = int((den_draws == 0).sum())
    valid = den_draws > 0
    if not valid.any():
        return {"ci95": None, "empty_denominators": empty, "valid_draws": 0}
    ratios = num_draws[valid] / den_draws[valid]
    lo, hi = np.quantile(ratios, [0.025, 0.975]).tolist()
    return {
        "ci95": [float(lo), float(hi)],
        "empty_denominators": empty,
        "valid_draws": int(valid.sum()),
    }


def summarize_subgroup(
    mask_test: np.ndarray,
    exact_rows: list[dict],
    test_records: list[dict],
    delta_metrics: np.ndarray,  # (N_test, 3): cov, exp_corr, brier
    ref_parts: np.ndarray,  # (N_test, 3): cal_ref, obs_res, brier_cal_ref
    boot_weights: np.ndarray,  # (NSIM, G)
    group_indices: list[list[int]],  # list of local test indices per sorted group_id
) -> tuple[dict, dict]:
    """Compute exact counts, conditional means, contributions, and bootstrap draws."""
    n_total = len(test_records)
    n_sub = int(mask_test.sum())
    n_groups_total = len(group_indices)
    n_groups_sub = sum(1 for idxs in group_indices if any(mask_test[i] for i in idxs))

    # Sign counts (exact Fraction vs float tolerance 1e-14)
    pos_ex = neg_ex = zero_ex = 0
    pos_tol = neg_tol = zero_tol = 0
    cal_pos_ex = cal_neg_ex = cal_zero_ex = 0
    sign_discrepancies = 0
    for i in np.flatnonzero(mask_test):
        dg_ex = exact_rows[i]["delta_gold_exact"]
        dg_fl = float(delta_metrics[i, 1])
        s_ex = 1 if dg_ex > 0 else (-1 if dg_ex < 0 else 0)
        s_fl = 1 if dg_fl > FLOAT_TOL else (-1 if dg_fl < -FLOAT_TOL else 0)
        if s_ex != s_fl:
            sign_discrepancies += 1
        if s_ex > 0:
            pos_ex += 1
        elif s_ex < 0:
            neg_ex += 1
        else:
            zero_ex += 1
        if s_fl > 0:
            pos_tol += 1
        elif s_fl < 0:
            neg_tol += 1
        else:
            zero_tol += 1

        cr_ex = exact_rows[i]["cal_ref_exact"]
        if cr_ex > 0:
            cal_pos_ex += 1
        elif cr_ex < 0:
            cal_neg_ex += 1
        else:
            cal_zero_ex += 1
    assert cal_pos_ex == 0

    # Group-level vectors: [indicator, contrib_cov, contrib_acc, contrib_brier, contrib_cal_ref, contrib_obs_res]
    # Note: every group in a given task has identical size (12 for Belebele, 4 for AG News).
    g_sizes = {len(idxs) for idxs in group_indices}
    assert len(g_sizes) == 1
    mat = np.column_stack([
        mask_test.astype(np.float64),
        delta_metrics * mask_test[:, None],
        ref_parts[:, :2] * mask_test[:, None],
    ])  # shape (N_test, 6)
    g_arr = np.stack([mat[idxs].mean(axis=0) for idxs in group_indices])  # (G, 6)
    # Verify exact equality with prompt-level means
    assert np.allclose(g_arr.mean(axis=0), mat.mean(axis=0), atol=1e-15, rtol=0)

    draws = boot_weights @ g_arr  # (NSIM, 6)
    den_draws = draws[:, 0]
    frac = float(n_sub / n_total)
    frac_ci = np.quantile(den_draws, [0.025, 0.975]).tolist()

    metric_cols = [
        ("coverage", 1),
        ("expected_correct", 2),
        ("brier", 3),
        ("calibrated_reference", 4),
        ("observed_residual", 5),
    ]
    metrics_out = {}
    for name, col in metric_cols:
        contrib = float(mat[:, col].mean())
        contrib_ci = np.quantile(draws[:, col], [0.025, 0.975]).tolist()
        cond_mean = float(mat[mask_test, col].mean()) if n_sub > 0 else None
        if n_sub > 0:
            assert abs(frac * cond_mean - contrib) < 1e-15
        cond_boot = ratio_bootstrap_ci(draws[:, col], den_draws)
        metrics_out[name] = {
            "conditional_mean": cond_mean,
            "conditional_ci95": cond_boot["ci95"],
            "empty_denominators": cond_boot["empty_denominators"],
            "contribution": contrib,
            "contribution_ci95": [float(contrib_ci[0]), float(contrib_ci[1])],
        }

    summary = {
        "renders": n_sub,
        "total_renders": n_total,
        "fraction": frac,
        "fraction_ci95": [float(frac_ci[0]), float(frac_ci[1])],
        "groups": n_groups_sub,
        "total_groups": n_groups_total,
        "gold_prob_change_signs_exact": {
            "positive": pos_ex,
            "negative": neg_ex,
            "zero": zero_ex,
        },
        "gold_prob_change_signs_tol_1e14": {
            "positive": pos_tol,
            "negative": neg_tol,
            "zero": zero_tol,
            "exact_vs_tol_discrepancies": sign_discrepancies,
        },
        "calibrated_utility_change_signs_exact": {
            "positive": cal_pos_ex,
            "negative": cal_neg_ex,
            "zero": cal_zero_ex,
        },
        "metrics": metrics_out,
    }
    raw_for_pooling = {
        "point_vec": mat.mean(axis=0),  # (6,)
        "draws": draws,  # (NSIM, 6)
        "renders": n_sub,
        "total_renders": n_total,
        "groups": n_groups_sub,
        "total_groups": n_groups_total,
        "signs_exact": (pos_ex, neg_ex, zero_ex),
        "signs_tol": (pos_tol, neg_tol, zero_tol, sign_discrepancies),
        "cal_signs_exact": (cal_pos_ex, cal_neg_ex, cal_zero_ex),
    }
    return summary, raw_for_pooling


def pool_subgroups(raw_list: list[dict]) -> dict:
    """Equal-task-weighted pooling of subgroup statistics and ratio bootstrap."""
    assert len(raw_list) == 2
    vec = np.mean([r["point_vec"] for r in raw_list], axis=0)  # (6,)
    draws = np.mean([r["draws"] for r in raw_list], axis=0)  # (NSIM, 6)
    den = float(vec[0])
    den_draws = draws[:, 0]
    frac_ci = np.quantile(den_draws, [0.025, 0.975]).tolist()

    metric_cols = [
        ("coverage", 1),
        ("expected_correct", 2),
        ("brier", 3),
        ("calibrated_reference", 4),
        ("observed_residual", 5),
    ]
    metrics_out = {}
    for name, col in metric_cols:
        contrib = float(vec[col])
        contrib_ci = np.quantile(draws[:, col], [0.025, 0.975]).tolist()
        cond_mean = float(contrib / den) if den > 0 else None
        if den > 0:
            assert abs(den * cond_mean - contrib) < 1e-15
        cond_boot = ratio_bootstrap_ci(draws[:, col], den_draws)
        metrics_out[name] = {
            "conditional_mean_equal_task": cond_mean,
            "conditional_ci95": cond_boot["ci95"],
            "empty_denominators": cond_boot["empty_denominators"],
            "contribution": contrib,
            "contribution_ci95": [float(contrib_ci[0]), float(contrib_ci[1])],
        }

    return {
        "renders_sum": sum(r["renders"] for r in raw_list),
        "total_renders_sum": sum(r["total_renders"] for r in raw_list),
        "equal_task_fraction": den,
        "equal_task_fraction_ci95": [float(frac_ci[0]), float(frac_ci[1])],
        "groups_sum": sum(r["groups"] for r in raw_list),
        "total_groups_sum": sum(r["total_groups"] for r in raw_list),
        "gold_prob_change_signs_exact_sum": {
            "positive": sum(r["signs_exact"][0] for r in raw_list),
            "negative": sum(r["signs_exact"][1] for r in raw_list),
            "zero": sum(r["signs_exact"][2] for r in raw_list),
        },
        "gold_prob_change_signs_tol_1e14_sum": {
            "positive": sum(r["signs_tol"][0] for r in raw_list),
            "negative": sum(r["signs_tol"][1] for r in raw_list),
            "zero": sum(r["signs_tol"][2] for r in raw_list),
            "exact_vs_tol_discrepancies": sum(r["signs_tol"][3] for r in raw_list),
        },
        "calibrated_utility_change_signs_exact_sum": {
            "positive": sum(r["cal_signs_exact"][0] for r in raw_list),
            "negative": sum(r["cal_signs_exact"][1] for r in raw_list),
            "zero": sum(r["cal_signs_exact"][2] for r in raw_list),
        },
        "metrics": metrics_out,
    }


def analyze_control_task(
    records: list[dict],
    data: np.ndarray,
    coord: str,
    ctrl_tree_idx: int,
    test_mask: np.ndarray,
    seed: int,
) -> tuple[dict, dict]:
    """Run full comparison + mechanism + exact matched-support analysis for one task & control."""
    delta = data[:, ev.RANK] - data[:, ctrl_tree_idx]
    group, boot_weights = ev.clustered(delta, records, test_mask, seed)
    paired = boot_weights @ group
    empirical = delta[test_mask].mean(axis=0)
    assert np.allclose(empirical, group.mean(axis=0), atol=1e-15, rtol=0)

    # Model-calibrated reference decomposition
    ref_detail, ref_avg, ref_paired = study.model_reference(records, data, coord, ctrl_tree_idx, test_mask, seed)
    # Also compute per-test-row ref_parts for subgroup breakdowns
    test_indices = np.flatnonzero(test_mask)
    test_records = [records[i] for i in test_indices]
    ctrl_tree_obj = ev.TREES[ctrl_tree_idx]
    exact_rows = [exact_row_laws(r, coord, ctrl_tree_obj) for r in test_records]

    cal_ref_test = np.array([float(x["cal_ref_exact"]) for x in exact_rows], dtype=np.float64)
    delta_test = delta[test_mask]
    obs_res_test = delta_test[:, 1] - cal_ref_test
    brier_cal_ref_test = delta_test[:, 2] + 2.0 * obs_res_test
    ref_parts_test = np.column_stack([cal_ref_test, obs_res_test, brier_cal_ref_test])
    assert np.allclose(ref_parts_test.mean(axis=0), ref_avg, atol=1e-14)

    # Group indices within test_records (matching ev.clustered sorted group_id order)
    by_gid = defaultdict(list)
    for local_i, r in enumerate(test_records):
        by_gid[r["group_id"]].append(local_i)
    sorted_gids = sorted(by_gid)
    group_indices = [by_gid[g] for g in sorted_gids]

    # Mechanism breakdown (reusing heldout_study.py)
    mech = study.mechanism(data, records, ctrl_tree_idx, test_mask)

    # Full 4-candidate support strata (exact Fraction determination)
    same_supp = np.array([x["same_support"] for x in exact_rows], dtype=bool)
    ident_law = np.array([x["identical_law"] for x in exact_rows], dtype=bool)
    same_supp_diff_law = same_supp & ~ident_law
    strict_subset = ~same_supp
    common_gold = np.array([x["gold_common"] for x in exact_rows], dtype=bool)
    both_excl = np.array([x["gold_both_excluded"] for x in exact_rows], dtype=bool)
    recovered = np.array([x["gold_recovered"] for x in exact_rows], dtype=bool)

    # Verify exact partition identities
    assert np.array_equal(same_supp | strict_subset, np.ones(len(test_records), dtype=bool))
    assert not (same_supp & strict_subset).any()
    assert not (same_supp & recovered).any()
    assert np.array_equal(common_gold | both_excl | recovered, np.ones(len(test_records), dtype=bool))

    strata_masks = {
        "same_support": same_supp,
        "same_support_diff_law": same_supp_diff_law,
        "same_support_identical_law": ident_law,
        "strict_subset_support": strict_subset,
        "common_gold_wider_event": common_gold,
    }
    strata_out = {}
    strata_raw = {}
    for sname, smask in strata_masks.items():
        s_summary, s_raw = summarize_subgroup(
            smask, exact_rows, test_records, delta_test, ref_parts_test, boot_weights, group_indices
        )
        strata_out[sname] = s_summary
        strata_raw[sname] = s_raw

    # Check exact additivity of contributions: same_support + strict_subset == full delta
    for m_idx, m_name in enumerate(ev.METRICS):
        s1 = strata_out["same_support"]["metrics"][m_name]["contribution"]
        s2 = strata_out["strict_subset_support"]["metrics"][m_name]["contribution"]
        assert abs((s1 + s2) - float(empirical[m_idx])) < 1e-14
        s1a = strata_out["same_support_diff_law"]["metrics"][m_name]["contribution"]
        s1b = strata_out["same_support_identical_law"]["metrics"][m_name]["contribution"]
        assert abs((s1a + s1b) - s1) < 1e-14

    # Cross-tabulation of full-support equality vs gold reachability status
    crosstab = {
        "same_support_and_common_gold": int((same_supp & common_gold).sum()),
        "same_support_and_both_excluded": int((same_supp & both_excl).sum()),
        "strict_subset_and_gold_recovered": int((strict_subset & recovered).sum()),
        "strict_subset_and_common_gold": int((strict_subset & common_gold).sum()),
        "strict_subset_and_both_excluded": int((strict_subset & both_excl).sum()),
    }
    assert sum(crosstab.values()) == len(test_records)

    out = {
        "control_tree_index": int(ctrl_tree_idx),
        "control_tree": repr(ctrl_tree_obj),
        "heldout_renders": int(test_mask.sum()),
        "heldout_groups": len(sorted_gids),
        "rank": ev.metric(data[test_mask, ev.RANK].mean(axis=0)),
        "control": ev.metric(data[test_mask, ctrl_tree_idx].mean(axis=0)),
        "raw_conditional": ev.metric(data[test_mask, ev.RAW].mean(axis=0)),
        "delta": ev.metric(empirical),
        "ci95": dict(zip(ev.METRICS, ev.interval(paired))),
        "mechanism": mech,
        "model_reference": ref_detail,
        "support_strata": strata_out,
        "support_vs_gold_crosstab": crosstab,
    }
    raw = {
        "empirical": empirical,
        "paired": paired,
        "ref_avg": ref_avg,
        "ref_paired": ref_paired,
        "mechanism": mech,
        "strata_raw": strata_raw,
        "crosstab": crosstab,
    }
    return out, raw


def run_backend(backend: str, prompts: dict, existing_json: dict) -> dict:
    """Run complete verification + fitted-fixed and flat controls for cpu or gpu."""
    assert backend in ("cpu", "gpu")
    result = {
        "backend": backend,
        "threshold": "9/10",
        "groups": {"belebele": [128, 128], "ag_news": [256, 256]},
        "bootstrap_draws": ev.NSIM,
        "float_tolerance_cross_check": FLOAT_TOL,
        "support_determination": "exact Fraction on binary64 integer_weights (cross-checked against float64 decoded_laws)",
        "post_hoc_note": "Flat top-p contrast and 4-candidate same-support subgroup analysis are post-hoc supplementary analyses on the frozen round4 held-out scores; fitted-fixed coverage gate matches the prespecified round4 primary analysis.",
        "input_sha256": {},
        "models": {},
    }

    for short, (model_name, model_sha) in study.MODELS.items():
        rows, hashes = study.score_rows(short, backend, prompts)
        for fname, digest in hashes.items():
            assert existing_json["input_sha256"][fname] == digest
        result["input_sha256"].update(hashes)

        model_out = {
            "model_name": model_name,
            "model_sha256": model_sha,
            "tasks": {},
            "pooled": {},
        }
        ctrl_raw_by_name = defaultdict(list)

        for task, (_, coord, _, _) in study.TASKS.items():
            records = [r for r in rows if r["task"] == task]
            data = ev.values(records, coord)
            test_mask = np.array([r["split"] == "test" for r in records], dtype=bool)
            base_seed = 20261128 + (100 if task == "ag_news" else 0)

            training = data[~test_mask, :ev.RANK, 0].sum(axis=0)
            ties = np.flatnonzero(training == training.max())
            fitted_tree = int(ties[0])

            # Cross-check against the prespecified study results
            prev_t = existing_json["models"][short]["tasks"][task]
            assert fitted_tree == prev_t["fitted_tree"]

            task_controls = {}
            for ctrl_name, ctrl_idx in [("fitted_fixed", fitted_tree), ("flat", ev.FLAT)]:
                c_out, c_raw = analyze_control_task(records, data, coord, ctrl_idx, test_mask, base_seed)
                if ctrl_name == "fitted_fixed":
                    for m in ev.METRICS:
                        assert abs(c_out["delta"][m] - prev_t["primary"]["delta"][m]) < 1e-14
                        assert np.allclose(c_out["ci95"][m], prev_t["primary"]["ci95"][m], rtol=0, atol=1e-14)
                    assert abs(c_out["model_reference"]["calibrated_reference"] - prev_t["model_reference"]["calibrated_reference"]) < 1e-14
                task_controls[ctrl_name] = c_out
                ctrl_raw_by_name[ctrl_name].append(c_raw)

            model_out["tasks"][task] = {
                "coordinate": coord,
                "fitted_tree": fitted_tree,
                "fit_ties": ties.tolist(),
                "full_structural_gap_count": int(prev_t["full_structural_gap_count"]),
                "full_structural_gap": float(prev_t["full_structural_gap"]),
                "label_mass_mean": float(np.mean([r["label_mass"] for r in records])),
                "controls": task_controls,
            }

        # Equal-task pooling for each control
        for ctrl_name, raw_list in ctrl_raw_by_name.items():
            pooled_main = study.pooled([x["empirical"] for x in raw_list], [x["paired"] for x in raw_list])
            pooled_ref_avg = np.mean([x["ref_avg"] for x in raw_list], axis=0)
            pooled_ref_draws = np.mean([x["ref_paired"] for x in raw_list], axis=0)
            pooled_ref = {
                "calibrated_reference": float(pooled_ref_avg[0]),
                "observed_residual": float(pooled_ref_avg[1]),
                "brier_calibrated_reference": float(pooled_ref_avg[2]),
                "ci95": ev.interval(pooled_ref_draws),
            }
            assert abs(pooled_ref["calibrated_reference"] + pooled_ref["observed_residual"] - pooled_main["rank_minus_fixed"]["expected_correct"]) < 1e-13
            assert abs(pooled_ref["brier_calibrated_reference"] - 2 * pooled_ref["observed_residual"] - pooled_main["rank_minus_fixed"]["brier"]) < 1e-13

            mech_keys = list(raw_list[0]["mechanism"].keys())
            pooled_mech = {
                k: float(np.mean([x["mechanism"][k]["contribution"] for x in raw_list]))
                for k in mech_keys
            }
            strata_keys = list(raw_list[0]["strata_raw"].keys())
            pooled_strata = {
                sk: pool_subgroups([x["strata_raw"][sk] for x in raw_list])
                for sk in strata_keys
            }
            # Verify pooled additivity
            for m_name in ev.METRICS:
                s1 = pooled_strata["same_support"]["metrics"][m_name]["contribution"]
                s2 = pooled_strata["strict_subset_support"]["metrics"][m_name]["contribution"]
                assert abs((s1 + s2) - pooled_main["rank_minus_fixed"][m_name]) < 1e-14

            crosstab_sum = {
                k: sum(x["crosstab"][k] for x in raw_list)
                for k in raw_list[0]["crosstab"]
            }

            if ctrl_name == "fitted_fixed":
                prev_p = existing_json["models"][short]["primary"]
                for m in ev.METRICS:
                    assert abs(pooled_main["rank_minus_fixed"][m] - prev_p["rank_minus_fixed"][m]) < 1e-14
                    assert np.allclose(pooled_main["ci95"][m], prev_p["ci95"][m], rtol=0, atol=1e-14)
                assert pooled_main["passes_coverage_gate"] == prev_p["passes_coverage_gate"]

            model_out["pooled"][ctrl_name] = {
                "rank_minus_control": pooled_main["rank_minus_fixed"],
                "ci95": pooled_main["ci95"],
                "passes_prespecified_1pp_coverage_gate": pooled_main["passes_coverage_gate"] if ctrl_name == "fitted_fixed" else None,
                "accuracy_components": pooled_mech,
                "model_reference": pooled_ref,
                "support_strata": pooled_strata,
                "support_vs_gold_crosstab_sum": crosstab_sum,
            }

        result["models"][short] = model_out

    result["prespecified_two_family_coverage_gate_passed"] = all(
        result["models"][s]["pooled"]["fitted_fixed"]["passes_prespecified_1pp_coverage_gate"]
        for s in study.MODELS
    )
    return result


def fmt_pp(v: float, ci=None, d: int = 3) -> str:
    s = f"{100 * v:+.{d}f}"
    if ci is not None:
        s += f" [{100 * ci[0]:+.{d}f}, {100 * ci[1]:+.{d}f}]"
    return s


def fmt_raw(v: float, ci=None, d: int = 5) -> str:
    s = f"{v:+.{d}f}"
    if ci is not None:
        s += f" [{ci[0]:+.{d}f}, {ci[1]:+.{d}f}]"
    return s


def render_markdown_summary(cpu: dict, gpu: dict) -> str:
    lines = [
        "# Supplementary Flat Top-p and Exact Matched-Support Analysis",
        "",
        "Fixed threshold $p = 0.90$, equal task weighting (Belebele printed coordinates, AG News fixed semantic coordinates), original held-out study train/test group splits, 10,000 paired group bootstrap draws (stratified by news topic class). All differences are **rank chain minus control**. Flat top-p comparisons and 4-candidate matched-support subgroup breakdowns are post-hoc supplementary analyses on the frozen held-out scores; fitted-fixed comparisons reproduce `results/prespecified/cpu_primary.json` (CPU primary) and `results/prespecified/gpu_sensitivity.json` (GPU sensitivity) exactly.",
        "",
    ]

    for label, res in [("CPU Primary", cpu), ("GPU Sensitivity", gpu)]:
        lines.extend([
            f"## {label}",
            "",
            f"Prespecified two-family fitted-fixed coverage gate ($\\ge +1.00$ pp point estimate and CI lower bound $> 0$ in both models): **{'PASS' if res['prespecified_two_family_coverage_gate_passed'] else 'FAIL'}**.",
            "",
            "### 1. Main Contrasts: Rank Chain Minus Control (Pooled and Per Task)",
            "",
            "| Model | Scope | Control | $\\Delta$ Coverage (pp, 95% CI) | $\\Delta$ 1-Draw Acc (pp, 95% CI) | $\\Delta$ Brier (95% CI) | Model Cal. Ref $w\\cdot(R-F)$ (pp) | Obs. Residual $(e_y-w)\\cdot(R-F)$ (pp) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for short, mname in [("qwen15", "Qwen2.5-1.5B"), ("lfm12", "LFM2.5-1.2B")]:
            m = res["models"][short]
            for ctrl, cname in [("fitted_fixed", "Fitted fixed"), ("flat", "Flat top-p (post-hoc)")]:
                p = m["pooled"][ctrl]
                lines.append(
                    f"| {mname} | **Pooled** | {cname} | "
                    f"{fmt_pp(p['rank_minus_control']['coverage'], p['ci95']['coverage'])} | "
                    f"{fmt_pp(p['rank_minus_control']['expected_correct'], p['ci95']['expected_correct'])} | "
                    f"{fmt_raw(p['rank_minus_control']['brier'], p['ci95']['brier'])} | "
                    f"{fmt_pp(p['model_reference']['calibrated_reference'])} | "
                    f"{fmt_pp(p['model_reference']['observed_residual'])} |"
                )
                for task, tname in [("belebele", "Belebele"), ("ag_news", "AG News")]:
                    tc = m["tasks"][task]["controls"][ctrl]
                    lines.append(
                        f"| {mname} | {tname} | {cname} | "
                        f"{fmt_pp(tc['delta']['coverage'], tc['ci95']['coverage'])} | "
                        f"{fmt_pp(tc['delta']['expected_correct'], tc['ci95']['expected_correct'])} | "
                        f"{fmt_raw(tc['delta']['brier'], tc['ci95']['brier'])} | "
                        f"{fmt_pp(tc['model_reference']['calibrated_reference'])} | "
                        f"{fmt_pp(tc['model_reference']['observed_residual'])} |"
                    )

        lines.extend([
            "",
            "### 2. Exact 4-Candidate Same-Support Subgroup (`supp(R) == supp(F)`, Descriptive Mechanism Check)",
            "",
            "*Estimand note:* Let $s_t$ be task $t$'s subgroup prompt fraction and $c_t$ its contribution to task $t$'s full-sample mean difference. In **Pooled** rows, raw render/group counts sum across the two tasks (`1536 + 1024 = 2560`), while the reported equal-task fraction is $(s_1+s_2)/2$, the pooled contribution is $(c_1+c_2)/2$, and the equal-task conditional mean is $(c_1+c_2)/(s_1+s_2)$. Conditional 95% CIs are percentiles over paired group-bootstrap draws with strictly positive denominator (`Empty Denom.` counts excluded zero-denominator draws; all main same-support rows have 0 empty denominators). Values printed as `+0.000` or `-0.000` reflect 3-decimal rounding of nonzero values; exact signs are stored in the JSON files.",
            "",
            "| Model | Scope | Control | Same-Support Renders (%) | Distinct Groups | Gold $\\Delta_y$ (+ / − / 0) | Cond. Mean $\\Delta_y$ (pp, 95% CI) | Contrib. to Full $\\Delta_y$ (pp, 95% CI) | Cond. Mean $w\\cdot(R-F)$ (pp) | Contrib. $w\\cdot(R-F)$ (pp) | Empty Denom. |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for short, mname in [("qwen15", "Qwen2.5-1.5B"), ("lfm12", "LFM2.5-1.2B")]:
            m = res["models"][short]
            for ctrl, cname in [("fitted_fixed", "Fitted fixed"), ("flat", "Flat top-p")]:
                ps = m["pooled"][ctrl]["support_strata"]["same_support"]
                sg = ps["gold_prob_change_signs_exact_sum"]
                acc = ps["metrics"]["expected_correct"]
                cal = ps["metrics"]["calibrated_reference"]
                lines.append(
                    f"| {mname} | **Pooled** | {cname} | "
                    f"{ps['renders_sum']}/{ps['total_renders_sum']} ({100*ps['equal_task_fraction']:.2f}% eq-task) | "
                    f"{ps['groups_sum']}/{ps['total_groups_sum']} | "
                    f"{sg['positive']} / {sg['negative']} / {sg['zero']} | "
                    f"{fmt_pp(acc['conditional_mean_equal_task'], acc['conditional_ci95'])} | "
                    f"{fmt_pp(acc['contribution'], acc['contribution_ci95'])} | "
                    f"{fmt_pp(cal['conditional_mean_equal_task'])} | "
                    f"{fmt_pp(cal['contribution'])} | "
                    f"{acc['empty_denominators']} |"
                )
                for task, tname in [("belebele", "Belebele"), ("ag_news", "AG News")]:
                    ts = m["tasks"][task]["controls"][ctrl]["support_strata"]["same_support"]
                    tsg = ts["gold_prob_change_signs_exact"]
                    tacc = ts["metrics"]["expected_correct"]
                    tcal = ts["metrics"]["calibrated_reference"]
                    lines.append(
                        f"| {mname} | {tname} | {cname} | "
                        f"{ts['renders']}/{ts['total_renders']} ({100*ts['fraction']:.2f}%) | "
                        f"{ts['groups']}/{ts['total_groups']} | "
                        f"{tsg['positive']} / {tsg['negative']} / {tsg['zero']} | "
                        f"{fmt_pp(tacc['conditional_mean'], tacc['conditional_ci95'])} | "
                        f"{fmt_pp(tacc['contribution'], tacc['contribution_ci95'])} | "
                        f"{fmt_pp(tcal['conditional_mean'])} | "
                        f"{fmt_pp(tcal['contribution'])} | "
                        f"{tacc['empty_denominators']} |"
                    )

        lines.extend([
            "",
            "### 3. Same-Support With Different Output Law (`supp(R) == supp(F)` and `R != F`) vs. Strict-Subset Support (`supp(F) < supp(R)`)",
            "",
            "| Model | Task | Control | Stratum | Renders (%) | Groups | Gold $\\Delta_y$ (+ / − / 0) | Cond. Mean $\\Delta_y$ (pp, 95% CI) | Contrib. $\\Delta_y$ (pp) | Contrib. $w\\cdot(R-F)$ (pp) | Empty Denom. |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for short, mname in [("qwen15", "Qwen2.5-1.5B"), ("lfm12", "LFM2.5-1.2B")]:
            m = res["models"][short]
            for task, tname in [("belebele", "Belebele"), ("ag_news", "AG News")]:
                for ctrl, cname in [("fitted_fixed", "Fitted fixed"), ("flat", "Flat top-p")]:
                    for sname, slabel in [("same_support_diff_law", "Same supp, R!=F"), ("strict_subset_support", "Strict subset")]:
                        ts = m["tasks"][task]["controls"][ctrl]["support_strata"][sname]
                        tsg = ts["gold_prob_change_signs_exact"]
                        tacc = ts["metrics"]["expected_correct"]
                        tcal = ts["metrics"]["calibrated_reference"]
                        cm = "—" if tacc["conditional_mean"] is None else fmt_pp(tacc["conditional_mean"], tacc["conditional_ci95"])
                        lines.append(
                            f"| {mname} | {tname} | {cname} | {slabel} | "
                            f"{ts['renders']}/{ts['total_renders']} ({100*ts['fraction']:.2f}%) | "
                            f"{ts['groups']}/{ts['total_groups']} | "
                            f"{tsg['positive']} / {tsg['negative']} / {tsg['zero']} | "
                            f"{cm} | "
                            f"{fmt_pp(tacc['contribution'])} | "
                            f"{fmt_pp(tcal['contribution'])} | "
                            f"{tacc['empty_denominators']} |"
                        )
        lines.extend([
            "",
            "### 4. Gold-Reachability Mechanism Decomposition and Cross-Tabulation with Full-Support Equality",
            "",
            "| Model | Scope | Control | Recovered Gold (renders / groups, mean $R_y$) | Recovered Contrib. (pp) | Common-Boundary Contrib. (pp) | Common-Nonboundary Contrib. (pp) | Common Rank-1 Contrib. (pp) | Crosstab: SS&CG / SS&BE / Sub&Rec / Sub&CG / Sub&BE |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for short, mname in [("qwen15", "Qwen2.5-1.5B"), ("lfm12", "LFM2.5-1.2B")]:
            m = res["models"][short]
            for ctrl, cname in [("fitted_fixed", "Fitted fixed"), ("flat", "Flat top-p")]:
                p = m["pooled"][ctrl]
                ac = p["accuracy_components"]
                ct = p["support_vs_gold_crosstab_sum"]
                rec_r = sum(m["tasks"][t]["controls"][ctrl]["mechanism"]["recovered"]["renders"] for t in ("belebele", "ag_news"))
                rec_g = sum(m["tasks"][t]["controls"][ctrl]["mechanism"]["recovered"]["groups"] for t in ("belebele", "ag_news"))
                ct_str = f"{ct['same_support_and_common_gold']} / {ct['same_support_and_both_excluded']} / {ct['strict_subset_and_gold_recovered']} / {ct['strict_subset_and_common_gold']} / {ct['strict_subset_and_both_excluded']}"
                lines.append(
                    f"| {mname} | **Pooled** | {cname} | {rec_r} / {rec_g} | "
                    f"{fmt_pp(ac['recovered'])} | {fmt_pp(ac['common_boundary'])} | {fmt_pp(ac['common_nonboundary'])} | {fmt_pp(ac['common_rank1'])} | {ct_str} |"
                )
                for task, tname in [("belebele", "Belebele"), ("ag_news", "AG News")]:
                    tc = m["tasks"][task]["controls"][ctrl]
                    tm = tc["mechanism"]
                    tct = tc["support_vs_gold_crosstab"]
                    rec = tm["recovered"]
                    mr = "—" if rec["mean_rank_gold"] is None else f"{100*rec['mean_rank_gold']:.2f}%"
                    tct_str = f"{tct['same_support_and_common_gold']} / {tct['same_support_and_both_excluded']} / {tct['strict_subset_and_gold_recovered']} / {tct['strict_subset_and_common_gold']} / {tct['strict_subset_and_both_excluded']}"
                    lines.append(
                        f"| {mname} | {tname} | {cname} | {rec['renders']} / {rec['groups']} ({mr}) | "
                        f"{fmt_pp(rec['contribution'])} | {fmt_pp(tm['common_boundary']['contribution'])} | {fmt_pp(tm['common_nonboundary']['contribution'])} | {fmt_pp(tm['common_rank1']['contribution'])} | {tct_str} |"
                    )
        total_disc = sum(
            res["models"][s]["pooled"][ctrl]["support_strata"][sk]["gold_prob_change_signs_tol_1e14_sum"]["exact_vs_tol_discrepancies"]
            for s in ("qwen15", "lfm12")
            for ctrl in ("fitted_fixed", "flat")
            for sk in ("same_support", "same_support_diff_law", "same_support_identical_law", "strict_subset_support", "common_gold_wider_event")
        )
        lines.extend([
            "",
            f"- Verification audit ({label}): exact Fraction vs. float tolerance (`1e-14`) sign discrepancies across all strata = **{total_disc}**; exact support inclusion and nonpositive calibrated utility assertions passed on 100% of held-out rows; fitted-fixed estimates and CIs match the prespecified baseline JSON files to $< 10^{{-14}}$.",
            "",
        ])

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("replay-output"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    prompts = study.checked_inputs()
    cpu_existing = json.loads((BASELINES / "cpu_primary.json").read_text(encoding="utf8"))
    gpu_existing = json.loads((BASELINES / "gpu_sensitivity.json").read_text(encoding="utf8"))

    cpu_res = run_backend("cpu", prompts, cpu_existing)
    gpu_res = run_backend("gpu", prompts, gpu_existing)

    (args.out_dir / "analysis_cpu.json").write_text(
        json.dumps(cpu_res, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    (args.out_dir / "analysis_gpu.json").write_text(
        json.dumps(gpu_res, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    summary_md = render_markdown_summary(cpu_res, gpu_res)
    (args.out_dir / "ANALYSIS_SUMMARY.md").write_text(summary_md, encoding="utf8")

    # Compact console report for spot-checking
    for bname, res in [("CPU", cpu_res), ("GPU", gpu_res)]:
        print(f"=== {bname} ===")
        for short in ("qwen15", "lfm12"):
            for ctrl in ("fitted_fixed", "flat"):
                p = res["models"][short]["pooled"][ctrl]
                v = p["rank_minus_control"]
                ss = p["support_strata"]["same_support"]
                print(
                    f"  {short} vs {ctrl:12s}: cov={100*v['coverage']:+.3f}pp, "
                    f"acc={100*v['expected_correct']:+.3f}pp, brier={v['brier']:+.5f}, "
                    f"same_supp={ss['renders_sum']}/{ss['total_renders_sum']} "
                    f"(eq-task {100*ss['equal_task_fraction']:.2f}%), "
                    f"ss_contrib={100*ss['metrics']['expected_correct']['contribution']:+.3f}pp"
                )


if __name__ == "__main__":
    main()
