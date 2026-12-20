"""Load the public score release and compute the original fixed-tree contrasts."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

import tree_evaluation as ev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
METADATA = DATA / "prompt-metadata"
SCORES = DATA / "scores"

MODELS={"qwen15":("Qwen2.5-1.5B-Instruct","d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8"),
        "lfm12":("LFM2.5-1.2B-Instruct","f6b981dcb86917fa463f78a362320bd5e2dc45445df147287eedb85e5a30d26a")}
TASKS={"belebele":("parallel","printed",256,12),"ag_news":("semantic","semantic",512,4)}


def checked_inputs():
    manifest=json.loads((DATA / "provenance" / "study_manifest.json").read_text())
    assert hashlib.sha256((ROOT / "protocols" / "heldout-replication.md").read_bytes()).hexdigest()==manifest["design_sha256"]
    rows={}
    metadata_hashes=json.loads((METADATA / "metadata_sha256.json").read_text())
    for filename,sha in metadata_hashes.items():
        p=METADATA / filename
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        for r in ev.rows_at(p):
            k=r["prompt_sha256"]
            assert k not in rows
            rows[k]=r
    assert len(rows)==5120
    for task,(_,_,n,size) in TASKS.items():
        group=defaultdict(list)
        for r in rows.values():
            if r["task"]==task:
                group[r["group_id"]].append(r)
        assert len(group)==n and set(group)==set(manifest["groups"][task])
        for g in group.values():
            assert len(g)==size and len({(r["language"],r["order"]) for r in g})==size
            assert len({(r["split"],r["gold_semantic"],r["item_id"]) for r in g})==1
            for lang in {r["language"] for r in g}:
                assert {r["gold_slot"] for r in g if r["language"]==lang}==set(range(4))
        assert sum(g[0]["split"]=="test" for g in group.values())==n//2
        if task=="ag_news":
            assert set(Counter((g[0]["gold_semantic"],g[0]["split"]) for g in group.values()).values())=={64}
    return rows


def score_rows(short,backend,prompts):
    folder = SCORES / backend
    if backend == "gpu":
        paths = [folder / f"{short}-prompts.jsonl"]
    else:
        paths = [folder / f"{short}-{i}.jsonl" for i in range(2)]
    rows=[r for p in paths for r in ev.rows_at(p)]
    assert len(rows)==len(prompts) and {r["prompt_sha256"] for r in rows}==set(prompts)
    for r in rows:
        assert (r["model"],r["model_sha256"])==MODELS[short] and r["input_tokens"]<=2048
        assert all(r[k]==v for k,v in prompts[r["prompt_sha256"]].items())
        raw=np.array(r["raw_probabilities"])
        assert len(set(r["label_ids"]))==4 and raw[r["gold_slot"]]==r["raw_gold"]
        assert np.allclose(raw/r["label_mass"],r["probabilities"],rtol=1e-14,atol=1e-15)
        assert abs(raw.sum()-r["label_mass"])<1e-13
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if backend == "cpu":
        audit=json.loads((folder / "assembly_audit.json").read_text())
        assert all(audit["sha256"][name]==value for name,value in hashes.items())
    return sorted(rows,key=ev.key),hashes


def mechanism(data,rows,tree,test):
    a=data[:,ev.RANK,1]
    b=data[:,tree,1]
    common=(a>0)&(b>0)
    delta=a-b
    new=(a>0)&(b==0)
    assert not ((a==0)&(b>0)).any() and (a[new]<=1/9+1e-13).all()
    rank=[]
    is_boundary=[]
    for r in rows:
        w=np.array(r["probabilities"])
        perm=r["slot_to_semantic"]
        indices=sorted(range(4),key=lambda i:(-w[i],perm[i] if r["task"]=="ag_news" else i))
        rank.append(indices.index(r["gold_slot"])+1)
        ints=ev.integer_weights(w)
        boundary=next(i for k,i in enumerate(indices) if 10*ints[i]>=9*sum(ints[j] for j in indices[k:]))
        is_boundary.append(boundary==r["gold_slot"])
    rank=np.array(rank)
    is_boundary=np.array(is_boundary)
    assert np.all(delta[common & ~is_boundary]<=1e-14)
    assert np.all(delta[common & (rank==1)]<=1e-14)
    masks={"recovered":new,"lost":(b>0)&(a==0),"common_increase":common&(delta>1e-14),
           "common_decrease":common&(delta< -1e-14),"common_unchanged":common&(abs(delta)<=1e-14),
           "both_excluded":(a==0)&(b==0),"common_rank1":common&(rank==1),"common_other":common&(rank!=1),
           "common_boundary":common&is_boundary,"common_nonboundary":common&~is_boundary}
    out={}
    terms=[]
    for name,mask in masks.items():
        use=mask&test
        contribution=delta*mask
        terms.append(contribution)
        out[name]={"renders":int(use.sum()),"groups":len({r["group_id"] for j,r in enumerate(rows) if use[j]}),
                   "contribution":float(contribution[test].mean()),"mean_rank_gold":float(a[use].mean()) if use.any() else None,
                   "mean_fixed_gold":float(b[use].mean()) if use.any() else None}
        if name in ("recovered","common_decrease") and use.any():
            center=float(np.median(delta[use]))
            j=min(np.flatnonzero(use),key=lambda i:(abs(delta[i]-center),rows[i]["prompt_sha256"]))
            out[name]["median_change_example"]={k:rows[j][k] for k in ("item_id","language","order","gold_slot","gold_semantic","prompt_sha256")}
            out[name]["median_change_example"].update(raw_gold=float(rows[j]["probabilities"][rows[j]["gold_slot"]]),
                            rank_gold=float(a[j]),fixed_gold=float(b[j]),original_gold_rank=int(rank[j]))
    assert np.allclose(sum(terms[:6]),delta,atol=1e-15)
    for i in (6,8):
        assert np.allclose(terms[0]+terms[i]+terms[i+1],delta,atol=1e-15)
    return out


def pooled(means,draws):
    v=np.mean(means,axis=0)
    ci=dict(zip(ev.METRICS,ev.interval(np.mean(draws,axis=0))))
    return {"rank_minus_fixed":ev.metric(v),"ci95":ci,
            "passes_coverage_gate":bool(v[0]>=.01 and ci["coverage"][0]>0)}


def model_reference(records,data,coord,tree,test,seed):
    reference=[]
    for r in records:
        w=np.asarray(r["probabilities"])
        if coord=="semantic":
            w=w[np.argsort(r["slot_to_semantic"])]
        laws=ev.decoded_laws(w)
        diff=(laws[ev.RANK]-laws[:ev.RANK])@w
        assert np.max(diff)<1e-13
        reference.append(diff[tree])
    reference=np.asarray(reference)
    observed=data[:,ev.RANK,1]-data[:,tree,1]
    residual=observed-reference
    brier=data[:,ev.RANK,2]-data[:,tree,2]
    parts=np.column_stack([reference,residual,brier+2*residual])
    avg=parts[test].mean(0)
    group,draw=ev.clustered(parts,records,test,seed)
    paired=draw@group
    return ({"calibrated_reference":float(avg[0]),"observed_residual":float(avg[1]),
             "brier_calibrated_reference":float(avg[2]),
             "ci95":ev.interval(paired),"trees_checked":len(records)*ev.RANK},avg,paired)

