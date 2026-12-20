"""Trace an exploratory gold-access flip using a rule chosen during scoring.

The secondary rule selects the first flip in frozen label-major order and
checks the resource-first law first within a request. See secondary.md.
"""
import argparse
import json
from pathlib import Path
from analyze import ORDERS,PANEL,HERE,PS,Q,load,read_edges,trie,local,decode,weights_from_log

def trace(root,w,target,p,calls):
    branch=[]
    total=Q(1)
    initial=Q(1)
    node=root
    while node.children:
        ranked=sorted([(sum(w[i] for i in c.ids),c) for c in node.children],
                      key=lambda z:(-z[0],min(z[1].ids)))
        assert sum(x for x,c in ranked)==initial
        cumulative=Q(0)
        for cut,(x,_) in enumerate(ranked):
            cumulative+=x
            if cumulative>=p*initial:break
        pos=next(j for j,(_,c) in enumerate(ranked) if target in c.ids)
        step={"before_cut_reach":float(total),"raw_parent_mass":float(initial),
              "retained_fraction":float(cumulative/initial),"retained":cut+1,"gold_group_rank":pos+1,
              "groups":[{"calls":[calls[i][0] for i in c.ids],"mass":float(x),
                         "conditional":float(x/initial)} for x,c in ranked]}
        branch.append(step)
        if pos>cut:
            total=Q(0)
            break
        initial,node=ranked[pos]
        total*=initial/cumulative
    assert total==local(root,w,p)[target]
    return {"hit":float(total),"branches":branch}

def find(data):
    paths=[[tuple(t) for t in data["paths"][s]] for s in ORDERS]
    roots=[trie(t,tuple(range(len(t)))) for t in paths]
    keys=list(map(tuple,data["forks"]))
    p=PS[0]
    for i,r in enumerate(data["rows"]):
        gold=r["gold"]
        edges=read_edges(r,keys,data["legal"])
        for tag,root in zip(PANEL,roots):
            w=decode(root,Q(1),lambda t:weights_from_log(t,edges))
            f,g=[local(t,w,p) for t in roots]
            if bool(f[gold])!=bool(g[gold]):
                calls=data["calls"]
                return dict(row=i,id=r["id"],gold_index=gold,gold=calls[gold],reference=tag,
                     raw_gold=float(w[gold]),p=float(p),
                     by_tree={name:trace(t,w,gold,p,calls) for name,t in zip(PANEL,roots)})
    return {"row":None}

if __name__=="__main__":
    if not __debug__:raise SystemExit("Assertions required")
    ap=argparse.ArgumentParser()
    ap.add_argument("--scores",type=Path,default=HERE/"scores.json")
    ap.add_argument("--out",type=Path,default=HERE/"example.json")
    a=ap.parse_args()
    ex=find(load(a.scores))
    a.out.write_text(json.dumps(ex,indent=2)+"\n",encoding="utf8")
    print("Selected zero-based row",ex["row"])
