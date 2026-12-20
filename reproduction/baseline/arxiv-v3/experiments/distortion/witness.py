"""Huffman compared with a tree that isolates the most likely token first."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from vocabulary import HERE, EXPERIMENTS, LOGITS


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
        w.sort()
        w = w[::-1]
        k = int(ref["k"])
        assert k == int(np.flatnonzero(w >= 9 * np.r_[np.cumsum(w[:0:-1])[::-1], 0.])[0]) + 1
        w1 = float(w[0])
        A = float(ref["huffman_model"])
        h = w[:k].copy()
        h[-1] += w[k:].sum()
        assert abs(float(h @ w[:k]) - A) < 1e-12
        eligible = w1 <= .1
        assert abs(w1 - .1) > 1.e-10
        assert eligible == bool(int(ref["rank_drops_top"]))
        if eligible:
            assert k > 1 and w[k-1] < w1
            A2 = (A - w1**2) / (1 - w1)
            assert abs(float((h[1:] / (1 - w1)) @ w[1:k]) - A2) < 1e-12
            assert A > A2
            rows.append(dict(row=i, k=k, w1=w1, A=A, alternative=A2, difference=A-A2))
    assert digest.hexdigest() == LOGITS
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    x = [r["difference"] for r in rows]
    print(len(rows), "eligible", min(x), np.median(x), max(x), np.mean(x), rows[int(np.argmax(x))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=EXPERIMENTS / "cloze-token-survival/results/items.jsonl")
    parser.add_argument("--table", type=Path, default=EXPERIMENTS.parent / "colm/internal/menus.csv")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "witness.csv")
    main(parser.parse_args())
