"""Check the two Markdown result tables and the routing claims against frozen data."""
import json
import math
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reproduction"
EXPERIMENTS = DATA / "baseline/arxiv-v3/experiments"


def read(path):
    return json.loads(path.read_bytes())


def table(markdown, header):
    lines = iter(markdown.splitlines())
    for line in lines:
        if line.startswith(f"| {header} |"):
            break
    else:
        raise AssertionError(f"Missing table headed {header}")
    assert next(lines).startswith("|---")
    rows = []
    for line in lines:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def check_example(readme, contraction):
    examples = read(DATA / "math/results.json")["examples"]["four_constructions"]
    intro = contraction["introductory_example"]
    weights = list(map(Fraction, intro["sorted_weights"]))
    rows = table(readme, "Grouping")
    keys = {"AB versus CD": "pairs", "Huffman": "huffman",
            "One contraction": "contracted", "Conditioning": "conditional"}
    assert [row[0] for row in rows] == list(keys)
    for name, support, kl, agreement, prob_c in rows:
        entry = examples[keys[name]]
        law = list(map(Fraction, entry["law"]))
        assert sum(law) == 1 and len(law) == len(weights) == 4
        assert support == ", ".join(k for k, q in zip("ABCD", law) if q)
        match = sum(w * q for w, q in zip(weights, law))
        divergence = sum(float(q) * math.log(q / w) for w, q in zip(weights, law) if q)
        assert match == Fraction(entry["agreement"])
        assert math.isclose(divergence, float(entry["kl_nats"]), abs_tol=1e-14)
        assert [kl, agreement, prob_c] == [
            f"{divergence:.6f}", f"{float(match):.6f}", f"{float(law[2]):.6f}" if law[2] else "0"
        ], name
    for key, method in (("huffman", "m1"), ("contracted", "m2")):
        assert examples[key]["law"] == intro[method]["output_sorted"]
    print("README four-answer probabilities, supports, KL and agreement passed.")


def check_kl(contraction):
    rows = table((ROOT / "ISIT.md").read_text(encoding="utf8"), "Construction")
    assert [row[0] for row in rows] == ["1 · Huffman", "2 · One contraction"]
    panel = contraction["interior"]
    for row, key in zip(rows, ("m1", "m2")):
        values = panel[key]
        factor = float(contraction["constants"][key]["factor"])
        assert row[1:] == [
            f"{float(values['median_ratio']):.4f}", f"{float(values['max_ratio']):.4f}",
            f"{factor:.4f}", f"{float(values['max_gap']):.6f}", str(values["optimal"])
        ], row[0]
    # The independent threshold sweep covers the same 539 cases for Huffman.
    summary = read(EXPERIMENTS / "distortion/summary.json")["four"]["cpu"]["90"]["pooled"]
    assert contraction["threshold"] == "9/10"
    assert summary["n"] == contraction["all_pairs"]["n"] == 5120
    assert summary["interior"]["n"] == panel["n"] == panel["strict_improvements"] == 539
    for stat in ("median", "max"):
        assert math.isclose(summary["interior"]["opt"][stat], float(panel["m1"][stat + "_ratio"]))
    assert math.isclose(summary["max_gap"], float(panel["m1"]["max_gap"]))
    for k, n, optimal in [("2", 368, 368), ("3", 171, 2)]:
        group = contraction["by_k"][k]
        assert group["n"] == n and group["m2"]["optimal"] == optimal
    print("ISIT Table I, threshold sweep and contraction counts passed.")

    utility = read(EXPERIMENTS / "utility/summary.json")
    for model, means in summary["equal_task_means"].items():
        for budget, metric in [("1", "hit1"), ("3", "hit3"), ("inf", "coverage")]:
            for tree, key in [("flat", "flat"), ("huffman", "huff")]:
                value = 100 * means[f"{tree}_{metric}"]
                assert math.isclose(value, utility[model][budget][key][0], abs_tol=1e-10)
    print("Four-choice coverage and hit rates agree across the two analyses.")


def check_routing(readme):
    run = read(EXPERIMENTS / "routing/results.json")
    assert not run["checks"]["precision_discrepancies"]
    panel = run["panels"]["0.90"]
    assert re.search(rf"\b{run['n']} JSON requests\b", readme)
    recovered = []
    for order in ("R", "A"):
        diff = panel[f"{order}_Huffman_minus_Local"]
        huff, local = panel[f"{order}_Huffman"], panel[f"{order}_{order}"]
        assert diff["lost"]["sum"] == 0
        gain = huff["coverage"]["sum"] - local["coverage"]["sum"]
        assert gain == diff["recovered"]["sum"]
        recovered.append(gain)
        hit = huff["hit"]["mean"] - local["hit"]["mean"]
        assert math.isclose(hit, diff["hit"]["mean"], abs_tol=1e-14)
        assert math.isclose(hit, diff["hit_new"]["mean"] + diff["hit_shared"]["mean"], abs_tol=1e-14)
        assert hit < 0 and f"fell by about {-100 * hit:.1f} percentage points" in readme
    assert re.search(rf"\b{recovered[0]} and {recovered[1]} additional requests\b", readme)
    for p in run["panels"].values():
        joint = p["joint"]
        total = p["fixed_R"]["changed"]["sum"] + p["fixed_A"]["changed"]["sum"]
        assert total == joint["changed_either"]["sum"] + joint["changed_both"]["sum"]
    print("README routing counts, hit-rate changes and overlap identities passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    contraction = read(DATA / "conditioning/contraction.json")
    check_example(readme, contraction)
    check_kl(contraction)
    check_routing(readme)
