"""Post-hoc threshold audit on the frozen four-option CPU holdout. No dependencies."""
import hashlib
import argparse
import json
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "theory"))
from verify_theorems import exact_decoder, expected, explicit_trees, make_rank_tree


def summarize():
    folder = ROOT / "data" / "scores" / "cpu"
    pinned_hashes = json.loads((folder / "assembly_audit.json").read_text())["sha256"]
    thresholds = [Fraction(s) for s in ("3/5", "2/3", "37/50", "3/4", "9/10")]
    trees = explicit_trees(15)
    rank = make_rank_tree(4)
    assert len(trees) == 26
    summary = {}
    for model in ("qwen15", "lfm12"):
        by_task = defaultdict(list)
        for shard in range(2):
            path = folder / f"{model}-{shard}.jsonl"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == pinned_hashes[path.name]
            for line in path.read_text(encoding="utf8").splitlines():
                row = json.loads(line)
                if row["split"] == "test":
                    by_task[row["task"]].append(row)
        for task, rows in sorted(by_task.items()):
            assert len(rows) == {"belebele": 1536, "ag_news": 1024}[task]
            assert len({r["prompt_sha256"] for r in rows}) == len(rows)
            for threshold in thresholds:
                reverse_count = support_count = uniform_count = 0
                reverse_groups = set()
                support_groups = set()
                largest_gap = Fraction(0)
                witness = None
                for row in rows:
                    # Label all candidate trees in the paper's probability-rank coordinates.
                    # Initial equal leaf weights break by printed (Belebele) or semantic index.
                    coords = row["slot_to_semantic"] if task == "ag_news" else range(4)
                    slots = sorted(range(4), key=lambda i: (-row["probabilities"][i], coords[i]))
                    ratios = [row["probabilities"][i].as_integer_ratio() for i in slots]
                    scale = max(den for _, den in ratios)
                    weights = tuple(num * (scale // den) for num, den in ratios)
                    uniform_count += len(set(weights)) == 1
                    decode, _, _ = exact_decoder(weights, threshold)
                    rank_law, _ = decode(rank)
                    chain_score = expected(rank_law, weights)
                    best_score = chain_score
                    best_tree = rank
                    missing = False
                    for tree in trees:
                        law, _ = decode(tree)
                        score = expected(law, weights)
                        if score < best_score:
                            best_score, best_tree = score, tree
                        if not law.keys() <= rank_law.keys():
                            missing = True
                    decode.cache_clear()
                    if missing:
                        support_count += 1
                        support_groups.add(row["group_id"])
                    if best_score < chain_score:
                        reverse_count += 1
                        reverse_groups.add(row["group_id"])
                        gap = (chain_score - best_score) / sum(weights)
                        if gap > largest_gap:
                            largest_gap = gap
                            witness = {
                                "prompt_sha256": row["prompt_sha256"],
                                "group_id": row["group_id"],
                                "ranked_printed_slots_zero_based": slots,
                                "ranked_probabilities": [row["probabilities"][i] for i in slots],
                                "minimizing_tree_in_rank_bitmasks": best_tree,
                                "rank_score": float(chain_score / sum(weights)),
                                "min_score": float(best_score / sum(weights)),
                            }
                summary[f"{model}/{task}/{threshold}"] = {
                    "records": len(rows),
                    "groups": len({r["group_id"] for r in rows}),
                    "uniform_records": uniform_count,
                    "outside_rank_support_records": support_count,
                    "outside_rank_support_groups": len(support_groups),
                    "utility_reversal_records": reverse_count,
                    "utility_reversal_groups": len(reverse_groups),
                    "largest_utility_reversal_pp": float(100 * largest_gap),
                    "largest_reversal_witness": witness,
                }
                if threshold >= Fraction(3, 4):
                    assert reverse_count == 0
                    assert support_count <= uniform_count
    return {"thresholds": list(map(str, thresholds)), "trees_per_record": len(trees),
            "source_sha256": pinned_hashes, "breakdown": summary}


if __name__ == "__main__":
    result = summarize()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("threshold_audit.json"))
    output = parser.parse_args().output
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for subset, stats in result["breakdown"].items():
        print(subset, stats["utility_reversal_records"], stats["outside_rank_support_records"],
              stats["largest_utility_reversal_pp"])
