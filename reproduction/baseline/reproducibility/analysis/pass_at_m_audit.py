"""Replay analytic multi-draw hit rates on the frozen CPU held-out records.

Run with Python and NumPy. No scores are generated and no tree is refitted.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import argparse
import json
import os
from pathlib import Path
import sys

# Use the original single-threaded bootstrap configuration.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

import numpy as np

import heldout_study as study
import tree_evaluation as ev

ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "data" / "scores" / "cpu"
REPORTED = (1, 2, 3, 5, 10, 20, 50, 100, "inf")
# Audit every integer through the largest finite budget to locate the first
# crossover, including integers omitted by the publication grid.
BUDGETS = (*range(1, 101), "inf")
CONTROLS = ("fitted_fixed", "flat")
METRICS = ("gold", "model")


def frozen_rows(reference):
    """Check both frozen digests before using any records in a contrast."""
    manifest = json.loads((CPU / "assembly_audit.json").read_text(encoding="utf8"))["sha256"]
    rows_by_model = {}
    verified = []
    for model in study.MODELS:
        rows = []
        for shard in (0, 1):
            path = CPU / f"{model}-{shard}.jsonl"
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if not digest == manifest[path.name] == reference["input_sha256"][path.name]:
                raise ValueError(f"Frozen shard digest mismatch: {path.name}")
            verified.append(path.name)
            for line in raw.splitlines():
                row = json.loads(line)
                if row["split"] == "test":
                    rows.append(row)
        if len(rows) != 2560 or len({r["prompt_sha256"] for r in rows}) != 2560:
            raise ValueError(f"Missing or duplicated held-out prompt: {model}")
        rows_by_model[model] = sorted(rows, key=ev.key)
    return rows_by_model, sorted(verified)


def task_laws(rows, coord, controls):
    """Use exactly the original coordinate order, tie rule and float64 laws."""
    weights, golds, laws = [], [], []
    indices = [ev.RANK, *controls]
    for r in rows:
        w = np.asarray(r["probabilities"], dtype=np.float64)
        gold = r["gold_slot"]
        if coord == "semantic":
            w = w[np.argsort(r["slot_to_semantic"])]
            gold = r["gold_semantic"]
        weights.append(w)
        golds.append(gold)
        laws.append(ev.decoded_laws(w)[indices])
    return np.asarray(weights), np.asarray(golds), np.stack(laws)


def hit(laws, m):
    if m == 1:
        return laws
    if m == "inf":
        return (laws > 0).astype(np.float64)
    # Stable evaluation of 1 - (1 - F)**m even for rare surviving leaves.
    with np.errstate(divide="ignore"):
        return -np.expm1(m * np.log1p(-laws))


def task_estimates(rows, weights, golds, laws, seed):
    """Columns are observed gold and the w-weighted model counterpart."""
    by_budget = []
    for m in BUDGETS:
        hits = hit(laws, m)
        delta = hits[:, 0] - hits[:, 1]
        by_budget.append(np.column_stack((
            delta[np.arange(len(rows)), golds],
            (weights * delta).sum(axis=1),
        )))
    all_deltas = np.column_stack(by_budget)
    group, draws = ev.clustered(all_deltas, rows, np.ones(len(rows), dtype=bool), seed)
    means = all_deltas.mean(axis=0)
    replicates = draws @ group
    means = means.reshape(len(BUDGETS), 2)
    replicates = replicates.reshape(ev.NSIM, len(BUDGETS), 2)
    return means, replicates


def record(point, ci):
    return {"delta": float(point), "ci95": ci.tolist(),
            "delta_pp": float(100 * point), "ci95_pp": (100 * ci).tolist()}


def endpoint_checks(means, intervals, reference, delta_key):
    out = {}
    for index, name in [(0, "expected_correct"), (-1, "coverage")]:
        actual = np.array([means[index, 0], *intervals[:, index, 0]])
        frozen = np.array([reference[delta_key][name], *reference["ci95"][name]])
        matches = actual.view(np.uint64) == frozen.view(np.uint64)
        if not matches.all():
            raise AssertionError(f"{name}: estimates/CI do not match: "
                                 f"{actual.tolist()} vs {frozen.tolist()}")
        out[name] = {"point_bitwise_identical": bool(matches[0]),
                     "ci95_bitwise_identical": bool(matches[1:].all())}
    return out


def first_positive(values, candidates):
    return next((m for m in candidates if values[m - 1] > 0), None)


def summarize(means, intervals, with_crossovers=False):
    out = {}
    for col, metric in enumerate(METRICS):
        values = means[:, col]
        lower = intervals[0, :, col]
        rows = {str(m): record(values[i], intervals[:, i, col])
                for i, m in enumerate(BUDGETS) if m in REPORTED}
        out[metric] = {"budgets": rows}
        if with_crossovers:
            assert values[0] < 0 and intervals[1, 0, col] < 0
            first = first_positive(values, range(1, 101))
            significant = first_positive(lower, range(1, 101))
            if first is None or significant is None:
                raise ValueError(f"No finite {metric} crossing in full integer scan")
            grid = REPORTED[:-1]
            out[metric]["crossover"] = {
                "first_positive_integer": first,
                "first_positive_lower_ci95_integer": significant,
                "first_positive_on_reported_grid": first_positive(values, grid),
                "first_positive_lower_ci95_on_reported_grid": first_positive(lower, grid),
                "integer_scan_through_both_crossings_and_budget_four": {
                    str(m): record(values[m - 1], intervals[:, m - 1, col])
                    for m in range(1, max(4, first, significant) + 1)
                },
            }
    return out


def main():
    reference = json.loads((ROOT / "results" / "analysis_cpu.json").read_text(encoding="utf8"))
    rows_by_model, verified = frozen_rows(reference)
    output = {
        "source": "round4/cpu_assembled; split == test; frozen CPU primary",
        "verified_shards_against_assembly_audit_and_analysis_cpu": verified,
        "heldout_model_prompt_records": sum(len(rows) for rows in rows_by_model.values()),
        "threshold": "9/10",
        "reported_budgets": list(REPORTED),
        "integer_crossover_search": [1, 100],
        "bootstrap_draws": ev.NSIM,
        "contrast": "rank chain minus control; equal mean of the two task estimates and paired draws",
        "ci": "pointwise 95% percentile intervals; CI crossings are descriptive",
        "estimands": {"gold": "hit probability for the single observed gold",
                      "model": "hit probability averaged over an independent label from w",
                      "finite": "1 - (1 - F_i)^m for independent draws with replacement",
                      "inf": "indicator(F_i > 0)"},
        "models": {},
    }
    for model, model_rows in rows_by_model.items():
        model_ref = reference["models"][model]
        pooled_raw = {c: [] for c in CONTROLS}
        result = {"tasks": {}, "pooled": {}}
        for task, (_, coord, n_source, renders) in study.TASKS.items():
            rows = [r for r in model_rows if r["task"] == task]
            sizes = Counter(r["group_id"] for r in rows)
            if len(sizes) != n_source // 2 or set(sizes.values()) != {renders}:
                raise ValueError(f"Source-group sizes differ for {model}/{task}")
            task_ref = model_ref["tasks"][task]
            assert coord == task_ref["coordinate"]
            ids = [task_ref["fitted_tree"], ev.FLAT]
            w, golds, laws = task_laws(rows, coord, ids)
            seed = 20261128 + (100 if task == "ag_news" else 0)
            task_out = {"coordinate": coord, "test_records": len(rows),
                        "source_groups": len(sizes), "bootstrap_seed": seed,
                        "strata": "topic" if task == "ag_news" else "all passages",
                        "controls": {}}
            for i, (control, tree_id) in enumerate(zip(CONTROLS, ids)):
                ctrl_ref = task_ref["controls"][control]
                assert tree_id == ctrl_ref["control_tree_index"]
                mean, draws = task_estimates(rows, w, golds, laws[:, [0, i + 1]], seed)
                intervals = np.quantile(draws, [.025, .975], axis=0)
                ctrl_out = summarize(mean, intervals)
                ctrl_out["tree_index"] = tree_id
                ctrl_out["endpoint_checks"] = endpoint_checks(mean, intervals, ctrl_ref, "delta")
                assert abs(mean[0, 1] - ctrl_ref["model_reference"]["calibrated_reference"]) < 1e-14
                pooled_raw[control].append((mean, draws))
                task_out["controls"][control] = ctrl_out
            result["tasks"][task] = task_out
        for control, samples in pooled_raw.items():
            task_means, task_draws = zip(*samples)
            mean = np.mean(task_means, axis=0)
            intervals = np.quantile(np.mean(task_draws, axis=0), [.025, .975], axis=0)
            ctrl_out = summarize(mean, intervals, with_crossovers=True)
            ctrl_out["endpoint_checks"] = endpoint_checks(
                mean, intervals, model_ref["pooled"][control], "rank_minus_control")
            result["pooled"][control] = ctrl_out
        output["models"][model] = result
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("pass_at_m_audit.json"))
    path = parser.parse_args().output
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for model, obj in output["models"].items():
        for control, pooled in obj["pooled"].items():
            cross = pooled["gold"]["crossover"]
            print(model, control, cross["first_positive_integer"],
                  cross["first_positive_lower_ci95_integer"])


if __name__ == "__main__":
    main()

