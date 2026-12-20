"""Read the small per-prefix CSVs without the model or cached logits."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from vocabulary import HERE, LOGITS


def main(args):
    assert __debug__
    output = {"logit_sha256": LOGITS, "inputs": {}}

    def read(path):
        data = path.read_bytes()
        output["inputs"][path.name] = hashlib.sha256(data).hexdigest()
        return [{k: float(v) if ("." in v or "e" in v) else int(v) for k, v in row.items()}
                for row in csv.DictReader(data.decode().splitlines())]

    rows, witness = read(args.tokens), read(args.witness)
    assert [r["row"] for r in rows] == list(range(1, 513))
    assert [r["row"] for r in witness] == [r["row"] for r in rows if r["rank_lost_top"]]
    for r in rows:
        assert r["k"] == r["huffman_types"]
        assert r["certified"] == int(r["k"] in (1, 2))
        assert bool(r["rank_incomplete"]) == (r["k"] > r["rank_types"])
        assert abs(r["huffman_mass"] + r["D"] - 1) < 2e-15
        if r["D"]:
            assert 1 - 1e-13 <= r["huffman_kl"] / -math.log1p(-r["D"]) <= -10 * math.log(.9) + 1e-13
        else:
            assert r["huffman_kl"] == 0
    for w in witness:
        assert rows[w["row"] - 1]["k"] == w["k"]
        assert w["w1"] < .1 and w["difference"] > 0
        assert abs((w["A"] - w["w1"]**2) / (1 - w["w1"]) - w["alternative"]) < 1.e-13
        assert abs(w["A"] - w["alternative"] - w["difference"]) < 1.e-13
    gaps = [r["difference"] for r in witness]
    rank_kl = np.array([r["rank_kl"] for r in rows])
    output.update(n=len(rows), k_counts=Counter(r["k"] for r in rows),
                  certified_k_gt_1=sum(r["k"] > 1 and r["certified"] for r in rows),
                  rank_lost_top=len(witness), huffman_lost_top=0,
                  rank_incomplete=sum(r["rank_incomplete"] for r in rows),
                  rank_kl_quartiles=np.quantile(rank_kl, [.25, .5, .75]).tolist(),
                  rank_kl_ge_10_top_retained=sum(r["rank_kl"] >= 10 and not r["rank_lost_top"] for r in rows),
                  rank_mass_lt_1e_6=sum(r["rank_mass"] < 1.e-6 for r in rows),
                  witness=dict(min=min(gaps), median=float(np.median(gaps)), max=max(gaps),
                               mean=float(np.mean(gaps)), largest=witness[int(np.argmax(gaps))]),
                  means={key: float(np.mean([r[key] for r in rows])) for key in rows[0] if
                         key.startswith(("huffman_", "flat_", "rank_"))})
    paired = {}
    weights = np.random.default_rng(20261127).integers(0, len(rows), size=(10000, len(rows)))
    for control in ("flat", "rank"):
        for metric in ("hit1", "coverage", "kl", "mass"):
            delta = np.asarray([r["huffman_" + metric] - r[control + "_" + metric] for r in rows])
            ci = np.quantile(delta[weights].mean(axis=1), [.025, .975])
            paired["huffman_" + metric + "_minus_" + control] = [float(delta.mean()), *ci.tolist()]
    output.update(paired=paired)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", newline="\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=Path, default=HERE / "tokens.csv")
    parser.add_argument("--witness", type=Path, default=HERE / "witness.csv")
    parser.add_argument("--output", type=Path, default=HERE / "tokens-summary.json")
    main(parser.parse_args())
