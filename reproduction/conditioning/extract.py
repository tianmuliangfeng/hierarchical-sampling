"""Regenerate the conditioning CSV from the packaged CPU evidence and check the reference."""
import csv
from collections import Counter, defaultdict
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "baseline"
DATA = V3 / "reproducibility"
ARCHIVE = json.loads((HERE / "archive_replay.json").read_bytes())
MODELS = {
    "qwen15": ("Qwen2.5-1.5B-Instruct", "d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8", [362, 425, 356, 422]),
    "lfm12": ("LFM2.5-1.2B-Instruct", "f6b981dcb86917fa463f78a362320bd5e2dc45445df147287eedb85e5a30d26a", [835, 879, 841, 889]),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def isolate(work):
    # No external zip, prompt bodies or workspace files are required.
    # The original extraction also checked unredacted inputs and exclusions.
    hashes = {}
    for name in ("test_check.py", "check.py", "summary.json"):
        rel = "arxiv-v3/experiments/distortion/" + name
        data = (V3 / rel).read_bytes()
        assert digest(data) == ARCHIVE["sha256"][rel]
        (work / name).write_bytes(data)
        hashes[rel] = digest(data)
    ref = json.loads((work / "summary.json").read_bytes())
    for model, part in itertools.product(MODELS, (0, 1)):
        name = f"{model}-{part}.jsonl"
        rel = "cpu_assembled/" + name
        data = (DATA / "data/scores/cpu" / name).read_bytes()
        hashes[rel] = digest(data)
        assert hashes[rel] == ref["inputs"][rel] == ARCHIVE["sha256"][rel]
        (work / name).write_bytes(data)
    return hashes, ref["four"]["cpu"]["90"]["pooled"]


def inputs(hashes):
    path = DATA / "data/provenance/study_manifest.json"
    hashes["manifest.json"] = digest(path.read_bytes())
    assert hashes["manifest.json"] == ARCHIVE["sha256"]["manifest.json"]
    manifest = json.loads(path.read_bytes())
    assert digest((DATA / "protocols/heldout-replication.md").read_bytes()) == manifest["design_sha256"]
    assert manifest["files"] == {k:v for k,v in ARCHIVE["sha256"].items() if k.startswith("prompts")}
    index = {}
    groups = defaultdict(set)
    directory = DATA / "data/prompt-metadata"
    expected = json.loads((directory / "metadata_sha256.json").read_bytes())
    for name, checksum in expected.items():
        raw = (directory / name).read_bytes()
        assert digest(raw) == checksum
        for r in map(json.loads, raw.splitlines()):
            key = r["prompt_sha256"]
            assert key not in index and len(key) == 64
            assert [r["item_id"], r["split"], r["gold_semantic"]] == manifest["groups"][r["task"]][r["group_id"]]
            rotation = int(r["order"][3:])
            assert r["slot_to_semantic"] == [(j - rotation) % 4 for j in range(4)]
            assert r["slot_to_semantic"][r["gold_slot"]] == r["gold_semantic"]
            groups[r["group_id"]].add((r["language"], rotation))
            index[key] = r
    assert len(index) == 5120
    for task, langs, n in (("belebele", ["en", "zh", "es"], 256), ("ag_news", ["en"], 512)):
        current = manifest["groups"][task]
        assert len(current) == n and all(groups[g] == set(itertools.product(langs, range(4))) for g in current)
        assert Counter(v[1] for v in current.values()) == {"train": n // 2, "test": n // 2}
        if task == "ag_news":
            assert Counter((v[1], v[2]) for v in current.values()) == dict.fromkeys(itertools.product(["train", "test"], range(4)), 64)
    return index


def historical_coverage(panels):
    """Check the cited earlier study's prespecified gold coverage result separately."""
    import numpy as np
    ref = json.loads((DATA / "results/prespecified/cpu_primary.json").read_bytes())["models"]
    report = {}
    for model in MODELS:
        estimates, draws = [], []
        for task, seed in [("belebele", 20261128), ("ag_news", 20261228)]:
            scores = panels[model, task]
            training = np.array([coverage for split, _, _, coverage in scores if split == "train"])
            successes = training[:, :-1].sum(axis=0)
            assert (successes == successes.max()).sum() == 1
            winner = successes.argmax()
            changes = defaultdict(list)
            strata = {}
            for split, group, label, coverage in scores:
                if split == "test":
                    changes[group].append(coverage[-1] - coverage[winner])
                    strata[group] = label if task == "ag_news" else 0
            ids = sorted(changes)
            assert len(ids) == (128 if task == "belebele" else 256)
            rng = np.random.Generator(np.random.PCG64(seed))
            replicate = np.zeros(10000)
            estimates.append(np.mean([np.mean(changes[g]) for g in ids]))
            for level in sorted(set(strata.values())):
                delta = np.array([np.mean(changes[g]) for g in ids if strata[g] == level])
                n = len(delta)
                replicate += rng.multinomial(n, np.full(n, 1 / n), size=10000) @ delta
            draws.append(replicate / len(ids))
        estimate = float(np.mean(estimates))
        ci = np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist()
        passed = estimate >= .01 and ci[0] > 0
        expected = ref[model]["primary"]
        assert abs(expected["rank_minus_fixed"]["coverage"] - estimate) < 1e-14
        assert all(abs(x - y) < 1e-14 for x, y in zip(expected["ci95"]["coverage"], ci))
        assert passed == expected["passes_coverage_gate"] == (model == "lfm12")
        report[model] = dict(rank_minus_fitted=estimate, ci95=ci, passed=passed)
    return report


def replay(work):
    hashes, ref = isolate(work)
    index = inputs(hashes)
    output = subprocess.check_output([sys.executable, "-B", "test_check.py"], cwd=work, text=True)
    assert "33280" in output
    print(output.strip())
    sys.path.insert(0, str(work))
    import check
    assert Path(check.__file__).resolve() == work / "check.py"
    records = defaultdict(list)
    panels = defaultdict(list)
    strings = io.StringIO()
    writer = csv.writer(strings, lineterminator="\n")
    writer.writerow(["model", "task", "group", "language", "rotation", "prompt_sha256", "A", "B", "C", "D"])
    for model, expected in MODELS.items():
        seen = set()
        for part in (0, 1):
            for r in map(json.loads, (work / f"{model}-{part}.jsonl").read_bytes().splitlines()):
                key = r["prompt_sha256"]
                assert key not in seen and all(r[k] == v for k, v in index[key].items())
                seen.add(key)
                assert (r["model"], r["model_sha256"], r["label_ids"]) == expected
                assert 0 < r["input_tokens"] <= 2048
                raw, probs, mass = r["raw_probabilities"], r["probabilities"], r["label_mass"]
                assert len(raw) == len(probs) == 4 and min(raw) > 0 and abs(math.fsum(raw) - mass) < 1e-14
                assert probs == [x / mass for x in raw]
                w = check.integers(probs)
                gold = r["gold_slot"]
                if r["task"] == "ag_news":
                    w = [w[r["slot_to_semantic"].index(i)] for i in range(4)]
                    gold = r["gold_semantic"]
                structures = check.make_trees(w, True)
                coverage = [int(gold in check.decode(t, 90)) for t in (*structures[-1], structures[1])]
                panels[model, r["task"]].append((r["split"], r["group_id"], r["gold_semantic"], coverage))
                if r["split"] != "test":
                    continue
                writer.writerow([model, r["task"], r["group_id"], r["language"], r["order"][-1], key, *probs])
                row = check.inspect(w, gold, structures, 90)
                row.update(id=model + "/" + key)
                records[model, r["task"]].append(row)
        assert seen == set(index)
    got = check.describe(list(itertools.chain.from_iterable(records.values())), 4)
    mismatches = {k: (got[k], ref[k]) for k in got if got[k] != ref[k]}
    assert not mismatches, mismatches
    vectors = strings.getvalue().encode("ascii")
    hashes["scores.csv"] = digest(vectors)
    hashes["historical_results.json"] = digest((DATA / "results/prespecified/cpu_primary.json").read_bytes())
    historical = historical_coverage(panels)
    (HERE / "scores.csv").write_bytes(vectors)
    result = {
        "python": platform.python_version(),
        "numpy": check.np.__version__,
        "sha256": hashes,
        "test_check": output.strip(),
        "source_prompts": len(index),
        "score_rows_validated": len(index) * len(MODELS),
        "pooled_describe_exactly_matches_reference": True,
        "historical_coverage_check": historical,
        "counts": {k: got[k] for k in ("n", "k1", "kd")},
        "interior": got["interior"]["opt"],
        "absolute_max": got["max_gap"],
    }
    for key, value in hashes.items():
        assert value == ARCHIVE["sha256"][key], key
    for key in ("test_check", "source_prompts", "score_rows_validated",
                "pooled_describe_exactly_matches_reference", "historical_coverage_check",
                "counts", "interior", "absolute_max"):
        assert result[key] == ARCHIVE[key], key
    print("Validated", result["score_rows_validated"], "CPU scores and regenerated",
          result["counts"]["n"], "test vectors. Historical coverage check reproduced.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory(prefix="archive-", dir=HERE) as path:
        replay(Path(path))
