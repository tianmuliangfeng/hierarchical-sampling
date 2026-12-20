"""Optional regeneration of token-level KL measurements from the Q8_0 cache."""
import argparse
import csv
import hashlib
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[2] / "experiments"
LOGITS = "b15907ca5b04987d09650d108948387106ec8909b5fa4bb4cb853bc627bdd847"


def huffman(weights, ascending):
    # Integer two-queue Huffman. Ties use ascending ID for leaves, creation
    # order for mergers and leaves first across queues, as in the cloze study.
    n = len(weights)
    leaves = deque((weights[i], i) for i in ascending)
    mergers = deque()
    children = []
    cuts = set()

    def pop():
        if leaves and (not mergers or leaves[0][0] <= mergers[0][0]):
            return leaves.popleft()
        return mergers.popleft()

    for i in range(n, 2 * n - 1):
        x, a = pop()
        y, b = pop()
        if y >= 9 * x:
            cuts.add(i)
        children.append((a, b))
        mergers.append((x + y, i))
    assert not leaves and len(mergers) == 1 and mergers[0][0] == sum(weights)
    if not cuts:
        return weights.copy()
    # Walk from the root. An uncut branch transmits its original integer mass.
    # Check that every encountered cut promotes a singleton before using it.
    out = [0] * n
    stack = [2 * n - 2]
    reached = 0
    while stack:
        i = stack.pop()
        if i < n:
            out[i] = weights[i]
        elif i in cuts:
            reached += 1
            a, b = children[i - n]
            assert b < n
            removed = [a]
            mass = weights[b]
            while removed:
                j = removed.pop()
                if j < n:
                    mass += weights[j]
                else:
                    removed.extend(children[j - n])
            out[b] = mass
        else:
            stack.extend(children[i - n])
    assert reached == 1 and sum(out) == sum(weights)
    return out


def rank(weights, descending):
    # Retained leaves are recorded in a sparse dictionary. Visiting the
    # remaining block has the same probability after dropping a singleton.
    total = remaining = sum(weights)
    visits = 1.
    out = {}
    for k, i in enumerate(descending, 1):
        mass = weights[i]
        if 10 * mass >= 9 * remaining:
            out[i] = visits
            return k, out
        if 10 * mass > remaining:
            out[i] = visits * (mass / remaining)
            visits *= (remaining - mass) / remaining
        remaining -= mass
    raise AssertionError("No terminal rank")


def score(w, targets, counts, ref):
    frac, exp = np.frexp(w)
    shifts = (exp - exp.min()).tolist()
    weights = [x << s for x, s in zip((frac * 2**53).astype(np.int64).tolist(), shifts)]
    total = sum(weights)
    ascending = np.argsort(w, kind="stable").tolist()
    descending = np.argsort(-w, kind="stable").tolist()
    k, rank_q = rank(weights, descending)
    assert abs(math.fsum(rank_q.values()) - 1) < 1e-12
    rank_kl = math.fsum(x * math.log(x / (weights[i] / total)) for i, x in rank_q.items())
    rank_mass = sum(weights[i] for i in rank_q) / total
    flat = {}
    mass = 0
    for i in descending:
        flat[i] = weights[i]
        mass += weights[i]
        if 10 * mass >= 9 * total:
            break
    flat_kl = math.log1p((total - mass) / mass)
    huff = huffman(weights, ascending)
    assert sum(map(bool, huff)) == k and all(huff[i] for i in descending[:k])
    D = sum(weights[i] for i in descending[k:]) / total
    h_kl = math.fsum((x / total) * math.log1p((x - y) / y)
                     for x, y in zip(huff, weights) if x > y)
    assert not D or 1 - 1e-13 <= h_kl / -math.log1p(-D) <= -10 * math.log(.9) + 1e-13
    assert D or h_kl == 0
    assert k == int(ref["k"])
    a = weights[descending[k - 1]]
    tail = sum(weights[i] for i in descending[k:])
    row = dict(k=k, D=D, certified=int(k * a + tail <= 10 * a),
               rank_lost_top=int(descending[0] not in rank_q),
               rank_incomplete=int(len(rank_q) < k))
    assert row["rank_lost_top"] == int(float(ref["rank_drops_top"]))
    for name, size, retained, kl, qs in (
        ("huffman", k, 1 - D, h_kl, [huff[i] / total for i in targets]),
        ("rank", len(rank_q), rank_mass, rank_kl, [rank_q.get(i, 0.) for i in targets]),
        ("flat", len(flat), mass / total, flat_kl, [flat.get(i, 0) / mass for i in targets]),
    ):
        cover = sum(c for c, q in zip(counts, qs) if q > 0) / sum(counts)
        hit = sum(c * q for c, q in zip(counts, qs)) / sum(counts)
        for key, value in (("types", size), ("mass", retained), ("coverage", cover), ("hit1", hit)):
            assert abs(float(ref[f"{name}_{key}"]) - value) < 2e-11, (name, key, value)
            row[f"{name}_{key}"] = value
        row[f"{name}_kl"] = kl
    assert 1 - D + 1e-13 >= max(rank_mass, mass / total)
    return row


def main(args):
    assert __debug__
    with args.table.open() as f:
        refs = list(csv.DictReader(f))
    items = [json.loads(r) for r in args.items.read_bytes().splitlines()]
    assert len(refs) == len(items) == 512
    digest = hashlib.sha256()
    rows = []
    for i, (item, ref) in enumerate(zip(items, refs), 1):
        with np.load(args.scratch / (item["sha256"] + ".npz"), allow_pickle=False) as data:
            logits = data["logits"].astype("<f4")
            digest.update(logits.tobytes())
        x = logits.astype(float)
        w = np.exp(x - x.max())
        w /= w.sum()
        assert len(w) == 151936 and (w > 0).all()
        ids, counts = zip(*[(int(r[0]), int(r[1])) for r in item["answers"]])
        rows.append(dict(row=i, **score(w, ids, counts, ref)))
        if i % 32 == 0:
            print(i, "prefixes checked", flush=True)
    assert digest.hexdigest() == LOGITS
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified SHA256", LOGITS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=EXPERIMENTS / "cloze-token-survival/results/items.jsonl")
    parser.add_argument("--table", type=Path, default=EXPERIMENTS.parent / "colm/internal/menus.csv")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "tokens.csv")
    main(parser.parse_args())
