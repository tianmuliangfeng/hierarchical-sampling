"""KL and support checks on archived four-choice and intent scores. CPU only."""
import argparse
from collections import Counter, defaultdict
import functools
import hashlib
import heapq
import itertools
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[2] / "experiments"
PERCENT = (90, 70, 80, 95, 99)
NSIM = 10000


def partitions(labels):
    """Canonical unordered set partitions via first occurrence."""
    if not labels:
        yield ()
    else:
        first, rest = labels[0], labels[1:]
        for blocks in partitions(rest):
            yield ((first,),) + blocks
            for i in range(len(blocks)):
                yield blocks[:i] + ((first,) + blocks[i],) + blocks[i + 1:]


@functools.lru_cache(None)
def trees(labels):
    if len(labels) == 1:
        return labels
    return tuple(t for blocks in partitions(labels) if len(blocks) >= 2
                 for t in itertools.product(*(trees(group) for group in blocks)))


class Node(NamedTuple):
    mass: int
    key: int
    children: tuple = ()


def branch(children):
    ordered = tuple(sorted(children, key=lambda u: (-u.mass, u.key)))
    return Node(sum(u.mass for u in ordered), min(u.key for u in ordered), ordered)


def make_trees(w, enum):
    leaves = [Node(x, i) for i, x in enumerate(w)]
    flat = branch(leaves)
    rank = flat.children[-1]
    for u in reversed(flat.children[:-1]):
        rank = branch([u, rank])
    queue = leaves.copy()
    heapq.heapify(queue)
    while len(queue) > 1:
        node = branch([heapq.heappop(queue), heapq.heappop(queue)])
        heapq.heappush(queue, node)

    @functools.lru_cache(None)
    def fill(shape):
        if isinstance(shape, int):
            return leaves[shape]
        return branch([fill(t) for t in shape])

    options = ()
    if enum:
        options = tuple(fill(t) for t in trees(tuple(range(len(w)))))
        assert len(options) == len(set(options)) == 26
        assert all(t in options for t in (rank, queue[0], flat))
        fill.cache_clear()
    return flat, rank, queue[0], options


def decode(root, u):
    """Propagate rational likelihood ratios (numerator, denominator)."""
    stack = [(root, 1, 1)]
    ratios = {}
    while stack:
        node, a, b = stack.pop()
        if node.children:
            keep = 0
            for j, child in enumerate(node.children, 1):
                keep += child.mass
                if 100 * keep >= u * node.mass:
                    break
            if keep != node.mass:
                a *= node.mass
                b *= keep
            for i in range(j):
                stack.append((node.children[i], a, b))
        else:
            ratios[node.key] = a, b
    return ratios


def stats(q, w, total, gold):
    probs = {i: x * w[i] / (y * total) for i, (x, y) in q.items()}
    assert abs(math.fsum(probs.values()) - 1) < 2e-14
    return {
        "kl": math.fsum(probs[i] * math.log1p((x - y) / y) for i, (x, y) in q.items() if x != y),
        "mass": sum(w[i] for i in q) / total,
        "types": len(q),
        "coverage": int(gold in q),
        "hit1": probs.get(gold, 0.),
        "hit3": 1 - (1 - probs.get(gold, 0.)) ** 3,
        "model": math.fsum(f * (w[i] / total) for i, f in probs.items())
    }


def same_law(q, r):
    return q.keys() == r.keys() and all(a * r[i][1] == b * r[i][0] for i, (a, b) in q.items())


def inspect(w, gold, structures, u):
    flat, rank, huff, options = structures
    total = sum(w)
    tail = total
    for k, node in enumerate(flat.children, 1):
        a = node.mass
        if 100 * a >= u * tail:
            tail -= a
            break
        tail -= a
    D = tail / total
    head = {x.key for x in flat.children[:k]}
    h = decode(huff, u)
    r = decode(rank, u)
    f = decode(flat, u)
    assert h.keys() == head and r.keys() <= head and f.keys() <= head
    bumped = [i for i, (x, y) in h.items() if x != y]
    assert len(bumped) == int(tail > 0)
    for i in bumped:
        x, y = h[i]
        assert w[i] == a and x * a == y * (a + tail)
    check = (k * a + tail) * (100 - u) - 100 * a
    top = flat.children[0].key
    assert check >= 0 or r.keys() == head
    entry = {"k": k, "D": D, "p": u, "certified": int(check <= 0),
             "equal_threshold": int(check == 0), "rank_lost_top": int(top not in r),
             "rank_incomplete": int(len(r) < k), "rank_differs": int(not same_law(r, h))}
    for name, law in (("flat", f), ("rank", r), ("huffman", h)):
        entry.update({name + "_" + key: v for key, v in stats(law, w, total, gold).items()})
    entry["raw_hit1"] = w[gold] / total
    entry["raw_hit3"] = 1 - (1 - w[gold] / total) ** 3
    hkl = entry["huffman_kl"]
    assert not D or 1 - 1e-13 <= hkl / -math.log1p(-D) <= -math.log(u / 100) * 100 / (100 - u) + 1e-13
    assert D or hkl == 0
    if options:
        union = set()
        common = set(range(4))
        optimum = math.inf
        nhead = 0
        miss = math.inf
        for opt in options:
            q = decode(opt, u)
            union.update(q)
            common.intersection_update(q)
            result = stats(q, w, total, gold)
            kl = result["kl"]
            optimum = min(kl, optimum)
            if q.keys() == head:
                nhead += 1
                assert kl <= hkl * (1 + 1e-13)
            else:
                assert kl > hkl
                miss = min(kl, miss)
            if u > 75 or check < 0:
                assert q.keys() <= r.keys() and result["model"] >= entry["rank_model"] - 2e-14
        assert union == head
        assert common == {i for i in range(4) if w[i] * 100 > total * (100 - u)}
        assert nhead > 0 and optimum <= hkl
        assert (tail == 0 and optimum == 0) or (tail > 0 and optimum >= -math.log1p(-D) * (1 - 1e-13))
        entry.update(opt=optimum, nhead=nhead, missing_min=miss, opt_gap=hkl - optimum)
    return entry


def integers(w):
    pairs = [float(q).as_integer_ratio() for q in w]
    denom = max(y for _, y in pairs)
    assert all(x > 0 for x, _ in pairs)
    return [x * (denom // y) for x, y in pairs]


def describe(rows, d):
    n = len(rows)
    assert n
    def report_ratios(sample):
        result = {"n": len(sample)}
        if sample:
            for baseline in (["lower", "opt"] if d == 4 else ["lower"]):
                ratios = [r["huffman_kl"] / (r["opt"] if baseline == "opt" else -math.log1p(-r["D"]))
                          for r in sample]
                assert min(ratios) >= 1 - 1e-12
                j = int(np.argmax(ratios))
                result[baseline] = {"median": float(np.median(ratios)), "mean": float(np.mean(ratios)),
                                    "p95": float(np.quantile(ratios, .95)), "max": ratios[j],
                                    "argmax": sample[j]["id"], "within_one_percent": sum(x <= 1.01 for x in ratios),
                                    "within_1e-12": sum(x <= 1 + 1e-12 for x in ratios)}
        return result
    out = {"n": n, "k1": sum(r["k"] == 1 for r in rows), "kd": sum(r["k"] == d for r in rows),
           "k1_certified": sum(r["k"] == 1 and r["certified"] for r in rows),
           "certified_k_gt_1": sum(r["k"] > 1 and r["certified"] for r in rows),
           "threshold_equal": sum(r["equal_threshold"] for r in rows),
           "rank_lost_top": sum(r["rank_lost_top"] for r in rows),
           "rank_incomplete": sum(r["rank_incomplete"] for r in rows),
           "rank_differs": sum(r["rank_differs"] for r in rows),
           "huffman_lost_top": 0,
           "positive": report_ratios([r for r in rows if r["D"]]),
           "interior": report_ratios([r for r in rows if 1 < r["k"] < d])}
    if d == 4:
        out["mean_heads"] = np.mean([r["nhead"] for r in rows]).item()
        out["max_gap"] = max(r["opt_gap"] for r in rows)
    metrics = [key for key in rows[0] if key.endswith(("_kl", "_mass", "_types", "_coverage",
                                                      "_hit1", "_hit3", "_model")) or key in ("opt", "D", "opt_gap")]
    out["means"] = {key: math.fsum(r[key] for r in rows) / n for key in metrics}
    return out


def resample(ids, strata, seed):
    rng = np.random.default_rng(seed)
    weights = np.empty((NSIM, len(ids)))
    for level in sorted(set(strata)):
        members = [j for j, s in enumerate(strata) if s == level]
        m = len(members)
        weights[:, members] = rng.multinomial(m, np.full(m, 1 / m), size=NSIM)
    return weights / len(ids)


def bootstrap(rows, seed):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    ids = sorted(groups)
    strata = [groups[i][0]["stratum"] for i in ids]
    table = np.array([[np.mean([r[key] for r in groups[i]]) for key in METRICS] for i in ids])
    deltas = table[:, :len(PAIRS)] - table[:, len(PAIRS):]
    return deltas.mean(0), resample(ids, strata, seed) @ deltas


PAIRS = [(t + "_" + key, "flat_" + key) for t in ("huffman", "rank")
         for key in ("coverage", "hit1", "hit3", "model", "kl", "mass")]
METRICS = [a for a, _ in PAIRS] + [b for _, b in PAIRS]


def intervals(results):
    est = np.mean([x for x, _ in results], axis=0)
    lo, hi = np.quantile(np.mean([x for _, x in results], axis=0), [.025, .975], axis=0)
    return {a + "_minus_flat": [e, l, h] for (a, _), e, l, h in zip(PAIRS, est.tolist(), lo.tolist(), hi.tolist())}


def main(args):
    assert __debug__
    out = {"inputs": {}, "four": {}, "intent": {}, "paired": {}}
    def read(path):
        payload = path.read_bytes()
        out["inputs"][path.parent.name + "/" + path.name] = hashlib.sha256(payload).hexdigest()
        return payload
    for backend in ("cpu", "gpu"):
        four = out["four"][backend] = {}
        panels = defaultdict(list)
        for model in ("qwen15", "lfm12"):
            files = ([args.four / "cpu_assembled" / f"{model}-{part}.jsonl" for part in range(2)]
                     if backend == "cpu" else [args.four / "gpu_scores" / f"{model}-prompts.jsonl"])
            data = [json.loads(row) for path in files for row in read(path).splitlines()]
            assert len(data) == len({r["prompt_sha256"] for r in data}) == 5120
            for r in data:
                if r["split"] != "test":
                    continue
                task = r["task"]
                w = integers(r["probabilities"])
                gold, group = r["gold_slot"], r["group_id"]
                if task == "ag_news":
                    w = [w[r["slot_to_semantic"].index(i)] for i in range(4)]
                    gold = r["gold_semantic"]
                structures = make_trees(w, True)
                for p in PERCENT:
                    entry = inspect(w, gold, structures, p)
                    entry.update(group=group, stratum=gold if task == "ag_news" else 0,
                                 id=model + "/" + r["prompt_sha256"])
                    panels[model, task, p].append(entry)
            draws = []
            for task, n, seed in (("belebele", 1536, 20261128), ("ag_news", 1024, 20261228)):
                rows = panels[model, task, 90]
                assert len(rows) == n and len({r["group"] for r in rows}) == (128 if task == "belebele" else 256)
                draws.append(bootstrap(rows, seed))
            out["paired"][backend + "/" + model] = intervals(draws)
        for p in PERCENT:
            strata = {model + "/" + task: rows for (model, task, pc), rows in panels.items() if pc == p}
            cells = {key: describe(rows, 4) for key, rows in strata.items()}
            pooled = describe(sum(strata.values(), []), 4)
            pooled["equal_task_means"] = {
                model: {key: sum(v["means"][key] for name, v in cells.items() if name.startswith(model)) / 2
                        for key in pooled["means"]} for model in ("qwen15", "lfm12")}
            four[p] = {"pooled": pooled, "panels": cells}
        print(backend, "p=.90", four[90]["pooled"]["interior"]["opt"], flush=True)
    for precision, folder in (("fp16", "scores-fp16"), ("fp32", "scores")):
        for size in ("1.5B", "3B"):
            data = json.loads(read(args.intent / folder / f"intent-{size}.json"))
            assert Counter(r["gold"] for r in data["rows"]) == {i: 15 for i in range(60)}
            panels = defaultdict(list)
            for j, r in enumerate(data["rows"]):
                x = np.asarray(r["logp"], dtype=float)
                probs = np.exp(x - x.max())
                w = integers(probs / probs.sum())
                structures = make_trees(w, False)
                for p in PERCENT:
                    entry = inspect(w, r["gold"], structures, p)
                    entry.update(id=j, group=j, stratum=r["gold"])
                    panels[p].append(entry)
            key = precision + "/" + size
            out["intent"][key] = {p: describe(rows, 60) for p, rows in panels.items()}
            out["paired"][key] = intervals([bootstrap(panels[90], 20261216)])
            print(key, "p=.90", out["intent"][key][90]["interior"]["lower"], flush=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--four", type=Path, default=EXPERIMENTS / "heldout-item-replication")
    parser.add_argument("--intent", type=Path, default=EXPERIMENTS / "intent-menus")
    parser.add_argument("--output", type=Path, default=HERE / "summary.json")
    main(parser.parse_args())
