"""Finite shared-tree optima and paired, group-held-out evaluation at fixed p=.90."""
from collections import defaultdict
from functools import cache
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "theory"))
from tree_enumeration import explicit_trees, leaves

TREES = explicit_trees(15)
METRICS = ("coverage", "expected_correct", "brier")
RANK, RAW, FLAT = 26, 27, TREES.index((1, 2, 4, 8))
NSIM = 10000


def rows_at(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def integer_weights(weights):
    ratios = [float(w).as_integer_ratio() for w in weights]
    scale = max(den for num, den in ratios)
    return [num * (scale // den) for num, den in ratios]


def decoded_laws(weights):
    """Compare every cutoff using integer arithmetic on the published binary64 values."""
    ints = integer_weights(weights)
    masses = [sum(w for k, w in enumerate(ints) if mask >> k & 1) for mask in range(16)]
    @cache
    def visit(tree):
        if isinstance(tree, int):
            return ((tree.bit_length()-1, 1.),)
        children = sorted(tree, key=lambda s: (-masses[leaves(s)], leaves(s) & -leaves(s)))
        kept = []
        total = 0
        for s in children:
            kept.append(s)
            total += masses[leaves(s)]
            if 10*total >= 9*masses[leaves(tree)]:
                break
        return tuple((i, masses[leaves(s)]/total*prob) for s in kept for i,prob in visit(s))

    ranks = sorted(range(4), key=lambda i: (-ints[i], i))
    tree = 1 << ranks[-1]
    for i in reversed(ranks[:-1]):
        tree = (1 << i, tree)
    q = np.zeros((28, 4))
    for j, t in enumerate((*TREES, tree)):
        for i, pr in visit(t):
            q[j,i] = pr
    q[RAW] = [w / masses[-1] for w in ints]
    assert np.allclose(q.sum(axis=1), 1, rtol=0, atol=1e-14)
    assert np.array_equal(q[RANK] > 0, (q[:RANK] > 0).any(axis=0))
    return q


def values(rows, coords):
    obs = []
    for r in rows:
        w = np.array(r["probabilities"])
        perm = np.array(r["slot_to_semantic"])
        assert sorted(perm.tolist()) == list(range(4)) and abs(w.sum()-1)<1e-8 and (w>0).all()
        assert int(perm[r["gold_slot"]]) == r["gold_semantic"] and 0 < r["label_mass"] <= 1.00000001
        gold = r["gold_slot"]
        if coords == "semantic":
            w = w[np.argsort(perm)]
            gold = r["gold_semantic"]
        q = decoded_laws(w)
        prob = q[:,gold]
        obs.append(np.column_stack([prob>0, prob, 1+np.square(q).sum(1)-2*prob]))
    return np.stack(obs)


def metric(v):
    return dict(zip(METRICS, np.asarray(v).tolist()))


def interval(a):
    return np.quantile(a,[.025,.975],axis=0).T.tolist()


def key(r):
    return (r["group_id"],r["item_id"],r["language"],r["order"])


def validate(rows, task):
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        assert r["task"] == task and key(r) not in seen
        groups[r["group_id"]].append(r)
        seen.add(key(r))
    langs = {r["language"] for r in rows}
    assert len(langs) == (3 if task=="belebele" else 1)
    assert len(groups) == {"belebele":64,"ag_news":128,"ag_news_names":32}[task]
    for group in groups.values():
        assert len({r["split"] for r in group}) == len({r["item_id"] for r in group}) == 1
        assert len({r["gold_semantic"] for r in group}) == 1
        assert len(group)==4*len(langs)
        for lang in langs:
            local = [r for r in group if r["language"]==lang]
            assert {r["order"] for r in local} == {"rot0","rot1","rot2","rot3"}
            assert len({r["prompt_sha256"] for r in local}) == 4
            assert len({r["gold_slot"] for r in local}) == 4
    assert sum(g[0]["split"]=="test" for g in groups.values())*2==len(groups)


def bootstrap_counts(ids, strata, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros((NSIM,len(ids)),dtype=int)
    for label in sorted(set(strata)):
        positions = [i for i, s in enumerate(strata) if s==label]
        out[:,positions] = rng.multinomial(len(positions),np.full(len(positions),1/len(positions)),size=NSIM)
    return out / len(ids)


def clustered(data,rows,mask,seed):
    indices = defaultdict(list)
    for i in np.flatnonzero(mask):
        indices[rows[i]["group_id"]].append(i)
    ids = sorted(indices)
    arr = np.stack([data[indices[g]].mean(0) for g in ids])
    strata = [rows[indices[g][0]]["gold_semantic"] if rows[0]["task"].startswith("ag_news") else 0 for g in ids]
    return arr, bootstrap_counts(ids,strata,seed)

