"""Replay finite routing masks and fixed-law counterfactuals. Only NumPy is needed."""
import argparse
import csv
import hashlib
import heapq
import json
import math
import os
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

HERE=Path(__file__).resolve().parent
ORDERS=("resource_first","action_first")
PANEL=("R","A")
PS=(Q(9,10),Q(4,5),Q(19,20))
SEED=20261219
REPS=10000

def sha(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()

def load(path):
    return json.loads(path.read_text(encoding="utf8"))

class Node(NamedTuple):
    ids: tuple
    children: tuple=()
    prefix: tuple=()
    tokens: tuple=()

def trie(paths, ids):
    """Discard unary edges but preserve all tokens in each scoring prefix."""
    if len(ids)==1: return Node(ids)
    j=0
    while len({paths[i][j] for i in ids})==1: j+=1
    toks=sorted({paths[i][j] for i in ids})
    parts=[tuple(i for i in ids if paths[i][j]==t) for t in toks]
    return Node(ids,tuple(trie(paths,g) for g in parts),paths[ids[0]][:j],tuple(toks))

def tree_keys(root):
    return {(root.prefix,t) for t in root.tokens}.union(*(tree_keys(c) for c in root.children))

def join(a,b):
    return Node(tuple(sorted(a.ids+b.ids)),(a,b))

def huffman(w):
    h=[(x,i,Node((i,))) for i,x in enumerate(w)]
    heapq.heapify(h)
    while len(h)>1:
        x,_,l=heapq.heappop(h)
        y,_,r=heapq.heappop(h)
        z=join(l,r)
        heapq.heappush(h,(x+y,z.ids[0],z))
    return h[0][2]

def chain(order):
    t=Node((order[-1],))
    for i in order[-2::-1]: t=join(Node((i,)),t)
    return t

def weights_from_log(root,edges):
    x=[edges[root.prefix,t] for t in root.tokens]
    peak=max(x)
    return [Q(math.exp(y-peak)) for y in x]

def decode(root,p,weight):
    """Descend the shortest mass prefix. Reach probabilities are exact fractions."""
    out=[Q(0)]*len(root.ids)
    def visit(node,reach):
        if not node.children:
            out[node.ids[0]]=reach
            return
        masses=weight(node)
        assert all(x>0 for x in masses)
        order=sorted(zip(masses,node.children),key=lambda z:(-z[0],z[1].ids[0]))
        threshold=p*sum(masses)
        kept=Q(0)
        for j,(x,_) in enumerate(order):
            kept+=x
            if kept>=threshold: break
        for x,c in order[:j+1]:
            visit(c,reach*x/kept)
    visit(root,Q(1))
    assert sum(out)==1
    return tuple(out)

def local(root,w,p):
    return decode(root,p,lambda t:[sum(w[i] for i in c.ids) for c in t.children])

def reach(w,p,order):
    tail=Q(1)
    for k,i in enumerate(order,1):
        a=w[i]
        if a>=p*tail: return k,tail-a,a
        tail-=a
    raise AssertionError("missing head")

def mask(f):
    return sum((1<<i) for i,x in enumerate(f) if x)

def tv(f,g):
    return sum(abs(x-y) for x,y in zip(f,g))/2

def compare(f,g,gold):
    """The first distribution uses the R tree and the second the A tree."""
    fr,fa=mask(f),mask(g)
    r,a=f[gold],g[gold]
    return dict(changed=int(fr!=fa),disjoint=int(not(fr&fa)),tv=float(tv(f,g)),
                changed_calls=(fr^fa).bit_count(),
                gold_flip=int(bool(r)!=bool(a)),gold_R_only=int(bool(r) and not a),
                gold_A_only=int(not r and bool(a)),coverage_A_minus_R=int(bool(a))-int(bool(r)),
                hit_A_minus_R=float(a-r),abs_hit_change=float(abs(a-r)))

def summarize_law(w,f,gold,p):
    m=sum(x for x,y in zip(w,f) if y)
    assert all(not y or y>=x for x,y in zip(w,f)) and tv(f,w)==1-m
    kl=math.fsum(float(y)*math.log1p(float((y-x)/x)) for x,y in zip(w,f) if y)
    return dict(size=mask(f).bit_count(),coverage=int(bool(f[gold])),hit=float(f[gold]),
                hit3=float(1-(1-f[gold])**3),mass=float(m),mass_below_p=int(m<p),
                lost_max=int(not f[max(range(len(w)),key=lambda i:w[i])]),
                kl=kl,agreement=float(sum(x*y for x,y in zip(w,f))))

def exact_panels(roots,edges,gold):
    w=[decode(root,Q(1),lambda t:weights_from_log(t,edges)) for root in roots]
    ids=tuple(range(len(w[0])))
    flat=Node(ids,tuple(Node((i,)) for i in ids))
    ordered=[sorted(ids,key=lambda i:(-v[i],i)) for v in w]
    alts=[{"Flat":flat,"Huffman":huffman(v),"Rank":chain(o)} for v,o in zip(w,ordered)]
    for p in PS:
        laws=[]
        panels={"raw":compare(*w,gold)}
        for b,(v,o) in enumerate(zip(w,ordered)):
            tag=PANEL[b]
            result={t:local(root,v,p) for t,root in zip(PANEL,roots)}
            assert result[tag]==decode(roots[b],p,lambda t:weights_from_log(t,edges))
            panels["fixed_"+tag]=compare(result["R"],result["A"],gold)
            result.update({key:local(root,v,p) for key,root in alts[b].items()})
            result["Raw"]=v
            k,d,a=reach(v,p,o)
            head=sum(1<<i for i in o[:k])
            h=result["Huffman"]
            assert mask(h)==head and tv(h,v)==d
            lifts=[(x,y) for x,y in zip(v,h) if y>x]
            assert lifts==([(a,a+d)] if d else [])
            qualifies=k+d/a<=1/(1-p)
            h_agree=sum(x*y for x,y in zip(v,h))
            info={}
            for key,f in result.items():
                values=summarize_law(v,f,gold,p)
                if key!="Raw":
                    assert mask(f)&head==mask(f)
                    if qualifies:
                        agree=sum(x*y for x,y in zip(v,f))
                        assert agree>=h_agree and (agree>h_agree or mask(f)==head)
                info[key]=values
                panels[tag+"_"+key]=values
            c=-math.log(float(p))/(1-float(p))
            hk=info["Huffman"]["kl"]
            assert hk<=c*float(d)+1e-13
            for key,f in result.items():
                if key=="Raw":continue
                if mask(f)==head: assert info[key]["kl"]<=hk+1e-13
                else: assert info[key]["kl"]>=hk-1e-13
            if qualifies:
                assert mask(result["Rank"])==head
            panels[tag+"_head"]=dict(k=k,m_eff=float(k+d/a),D=float(d),k1=int(k==1),
                  k_all=int(k==len(v)),certified=int(qualifies),certified_multi=int(qualifies and k>1),
                  local_full=int(mask(result[tag])==head),
                  rank_full=int(mask(result["Rank"])==head),
                  huff_vs_local_negative=int(h_agree<sum(x*y for x,y in zip(v,result[tag]))),
                  huff_vs_local_positive=int(h_agree>sum(x*y for x,y in zip(v,result[tag]))))
            for key in (tag,"Flat","Rank"):
                label="Local" if key==tag else key
                delta={t:info["Huffman"][t]-info[key][t] for t in info[key]}
                delta["recovered"]=int(bool(h[gold]) and not result[key][gold])
                delta["lost"]=int(not h[gold] and bool(result[key][gold]))
                assert not delta["lost"]
                delta["recovered_certified"]=delta["recovered"]*int(qualifies)
                delta["recovered_uncertified"]=delta["recovered"]*int(not qualifies)
                for metric in ("hit","hit3"):
                    delta[metric+"_new"]=delta[metric] if delta["recovered"] else 0.
                    delta[metric+"_shared"]=delta[metric]-delta[metric+"_new"]
                panels[tag+"_Huffman_minus_"+label]=delta
            laws.append(result)
        panels["actual"]=compare(laws[0]["R"],laws[1]["A"],gold)
        panels["joint"]={}
        for key in ("changed","gold_flip"):
            x,y=panels["fixed_R"][key],panels["fixed_A"][key]
            panels["joint"][key+"_either"]=int(x or y)
            panels["joint"][key+"_both"]=int(x and y)
            panels["joint"][key+"_mean"]=(x+y)/2
        yield p,panels,laws,w

def decode_high_precision(paths,edge):
    """Build raw leaves independently by enumerating next-token alternatives."""
    table={}
    for seq in paths:
        for j,t in enumerate(seq): table.setdefault(seq[:j],set()).add(t)
    w=[]
    for seq in paths:
        val=D(1)
        for j,t in enumerate(seq):
            pre=seq[:j]
            if len(table[pre])==1:continue
            s={x:D.from_float(edge[pre,x]) for x in sorted(table[pre])}
            peak=max(s.values())
            nums={x:(y-peak).exp() for x,y in s.items()}
            val*=nums[t]/sum(nums.values())
        w.append(val)
    return w,table

def check_high_precision(paths,w,table,p,exact):
    """Prune all groups from the light end, including nodes later unreachable."""
    q=D(p.numerator)/D(p.denominator)
    live=set(range(len(paths)))
    margin=D(1)
    for pre,opts in table.items():
        if len(opts)==1:continue
        groups=[tuple(i for i,t in enumerate(paths) if t[:len(pre)+1]==pre+(x,)) for x in opts]
        groups.sort(key=lambda g:(sum(w[i] for i in g),-g[0]))
        total=sum(sum(w[i] for i in g) for g in groups)
        value=total
        for g in groups:
            after=value-sum(w[i] for i in g)
            margin=min(margin,abs(after/total-q))
            if after<q*total:break
            value=after
            live.difference_update(g)
    return sum(1<<i for i in live)==mask(exact),float(margin)

def validate_direct(checks,edges,paths,indices):
    wanted={(i,s,j) for i in indices for s in ORDERS for j in (0,15,31)}
    err=[]
    for c in checks:
        i,s,j=c["row"],c["order"],c["idx"]
        wanted.remove((i,s,j))
        t=paths[ORDERS.index(s)][j]
        assert len(c["direct"])==len(t)
        for n,x in enumerate(c["direct"]):
            if (t[:n],t[n]) in edges[i]:
                err.append(abs(x-edges[i][t[:n],t[n]]))
    assert not wanted
    return dict(direct_paths=len(checks),branch_scores=len(err),nonidentical=sum(x!=0 for x in err),
                max_abs_logp_error=max(err),mean_abs_logp_error=mean(err))

def boot_weights(m):
    """Multinomial weights within each fixed label, shared by every contrast."""
    gen=np.random.Generator(np.random.PCG64(SEED))
    sample=gen.integers(m,size=(REPS,32,m))
    sample+=m*np.arange(32)[None,:,None]
    out=np.zeros((REPS,32*m),dtype=np.float64)
    np.add.at(out,(np.arange(REPS)[:,None],sample.reshape(REPS,-1)),1)
    assert np.all(out.reshape(REPS,32,m).sum(axis=2)==m)
    return out

def aggregate(rows,weights):
    cols=[(a,b) for a,z in rows[0].items() for b in z]
    mat=np.array([[r[a][b] for a,b in cols] for r in rows])
    theta=mat.mean(axis=0)
    intervals=np.quantile((weights@mat)/len(rows),[.025,.975],axis=0)
    panels={}
    for j,(a,b) in enumerate(cols):
        info=dict(mean=float(theta[j]),lo=float(intervals[0,j]),hi=float(intervals[1,j]))
        if all(isinstance(r[a][b],int) for r in rows):
            info["sum"]=int(mat[:,j].sum())
        if b in ("tv","k","size","mass","kl"):
            info.update(min=float(mat[:,j].min()),max=float(mat[:,j].max()),median=float(median(mat[:,j])))
        panels.setdefault(a,{})[b]=info
    return panels

def read_edges(record,keys,legal):
    assert len(record["edge_logp"])==len(legal)
    e={}
    for k,acts,values in zip(keys,legal,record["edge_logp"]):
        assert len(values)==len(acts)
        for token,x in zip(acts,values):
            assert math.isfinite(x)
            e[k,token]=x
    return e

def run(scores,out,pilot=False,sensitivity=False):
    d=load(scores)
    rows=d["rows"]
    m=2 if (pilot or sensitivity) else 15
    if sensitivity:
        assert d["meta"]["gguf"]=="ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
    assert len(rows)==len({r["id"] for r in rows})==m*32
    assert all(r["gold"]==i//m for i,r in enumerate(rows))
    if m==15:
        assert sha("".join(f"{r['id']} {r['gold']} {r['prompt_hash']}\n" for r in rows))==d["meta"]["ordered"]
    paths=[[tuple(t) for t in d["paths"][s]] for s in ORDERS]
    roots=[trie(v,tuple(range(32))) for v in paths]
    keys=list(map(tuple,d["forks"]))
    edges=[read_edges(r,keys,d["legal"]) for r in rows]
    union=set().union(*(tree_keys(t) for t in roots))
    assert all(set(e)==union for e in edges)
    direct=validate_direct(d["checks"],edges,paths,[0,len(rows)//2-1,len(rows)-1])
    report=dict(n=len(rows),sha256=hashlib.sha256(scores.read_bytes()).hexdigest(),
                seed=SEED,bootstrap=REPS,checks=direct,panels={})
    by_p={p:[] for p in PS}
    discrepancies=[]
    margin=1.
    raw_error=0.
    csv_rows=[]
    for i,(r,e) in enumerate(zip(rows,edges)):
        with localcontext() as ctx:
            ctx.prec=80
            alt=[decode_high_precision(t,e) for t in paths]
        for p,panels,laws,w in exact_panels(roots,e,r["gold"]):
            by_p[p].append(panels)
            item={"id":r["id"],"gold":r["gold"],"p":f"{float(p):.2f}"}
            with localcontext() as ctx:
                ctx.prec=80
                for j,tag in enumerate(PANEL):
                    raw_error=max(raw_error,max(abs(float(x)-float(y)) for x,y in zip(alt[j][0],w[j])))
                    for t,name in enumerate(PANEL):
                        ok,gap=check_high_precision(paths[t],alt[j][0],alt[t][1],p,laws[j][name])
                        if not ok: discrepancies.append([i,tag,name,float(p)])
                        margin=min(margin,gap)
                    for key,f in laws[j].items():
                        item[tag+"_"+key+"_mask"]=f"{mask(f):08x}"
            for tag,stats in panels.items():
                if tag in {"actual","raw","fixed_R","fixed_A","R_head","A_head"}:
                    for key,value in stats.items():item[tag+"_"+key]=value
            csv_rows.append(item)
        if (i+1)%32==0: print("replayed",i+1,flush=True)
    report["checks"].update(precision=80,raw_max_abs=raw_error,
                 support_comparisons=4*len(rows)*len(PS),precision_discrepancies=discrepancies,
                 smallest_threshold_gap=margin)
    weights=boot_weights(m)
    out.mkdir(exist_ok=True,parents=True)
    for p,records in by_p.items():
        key=f"{float(p):.2f}"
        agg=aggregate(records,weights)
        report["panels"][key]=agg
        for name in ("raw","actual","fixed_R","fixed_A"):
            z=agg[name]
            print(key,name,z["changed"],z["gold_flip"]["sum"],z["tv"]["mean"])
    if pilot:
        z=report["panels"]["0.90"]
        assert [z[x]["changed"]["sum"] for x in ("raw","actual","fixed_R","fixed_A")]==[0,48,12,16]
        assert [z[x]["disjoint"]["sum"] for x in ("raw","actual","fixed_R","fixed_A")]==[0,4,0,0]
        assert [round(z[x]["tv"]["mean"],4) for x in ("raw","actual","fixed_R","fixed_A")]==[.3678,.3626,.0091,.0118]
    with (out/"requests.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    (out/"results.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report["checks"])

if __name__=="__main__":
    if not __debug__: raise SystemExit("Assertions required")
    a=argparse.ArgumentParser()
    a.add_argument("--scores",type=Path,default=HERE/"scores.json")
    a.add_argument("--out",type=Path,default=HERE)
    mode=a.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true",help="test the known 64-request output")
    mode.add_argument("--sensitivity",action="store_true",help="score the exploratory 0.5B checkpoint")
    cfg=a.parse_args()
    run(cfg.scores,cfg.out,cfg.pilot,cfg.sensitivity)
