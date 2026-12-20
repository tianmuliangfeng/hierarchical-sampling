"""Exploratory numerical check on all primary gold-access flips and three fixed sentinels.
Acquisition evaluates R and A separately. The offline path reconstructs both experiments.
"""
from pathlib import Path
import json,argparse
from analyze import ORDERS,PANEL,HERE,PS,Q,load,read_edges,trie,local,decode,weights_from_log

d=load(HERE/'scores.json')
keys=list(map(tuple,d['forks']))
roots={s:trie([tuple(t) for t in d['paths'][s]],tuple(range(32))) for s in ORDERS}
def diagnostics(r,s,edges):
    w=decode(roots[s],Q(1),lambda t:weights_from_log(t,edges))
    out=[local(roots[f],w,PS[0]) for f in ORDERS]
    hit=[float(f[r['gold']]) for f in out]
    masks=[sum(2**i for i,x in enumerate(f) if x) for f in out]
    side=int(hit[0]>0)-int(hit[1]>0)
    return dict(hit=hit,side=side,masks=masks)
def orig(r,s):
    return diagnostics(r,s,read_edges(r,keys,d['legal']))
old=[{s:orig(r,s) for s in ORDERS} for r in d['rows']]
flips=[i for i,row in enumerate(old) if any(x['side'] for x in row.values())]
assert len(flips)==8
subset=sorted(set(flips+[0,239,479]))
def dump(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
def acquire(a):
    from acquire import digest,inputs,Llama,skeleton,GGUF,sha,ROOT,PILOT
    assert digest(a.model)==GGUF
    assert digest(a.bin/'llama.dll')==load(PILOT/'edges.json')['meta']['dll_sha256']
    inp=inputs(ROOT/'colm/tmp/clinc/data')
    model=Llama(a.bin,a.model)
    out={}
    try:
        _,paths,prefixes,forks=skeleton(model)
        for i in subset:
            key,gold,q=inp[i]
            r=d['rows'][i]
            assert (key,gold,sha(q))==(r['id'],r['gold'],r['prompt_hash'])
            u=model.encode(q)
            out[str(i)]={}
            for s in ORDERS:
                t=paths[s]
                onpath={path[:j] for path in t for j in range(len(path))}
                ff={k:v for k,v in forks.items() if k in onpath and len({z[len(k)] for z in t if z[:len(k)]==k})>1}
                needed={k[:j] for k in ff for j in range(len(k)+1)}
                pp=[p for p in prefixes if p in needed]
                assert len(pp)==len(needed)
                vals=model.evaluate(u,pp,t,ff)
                out[str(i)][s]=dict(indices=[keys.index(k) for k in ff],edge_logp=vals)
                print(i,s,len(vals),flush=True)
    finally:model.close()
    dump('separate-scores.json',out)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bin',type=Path)
    parser.add_argument('--model',type=Path)
    a=parser.parse_args()
    if a.model:acquire(a)
    data=load(HERE/'separate-scores.json')
    assert sorted(map(int,data))==subset
    results=[]
    for i in subset:
        for s in ORDERS:
            record=data[str(i)][s]
            idx=record['indices']
            e=read_edges(record,[keys[t] for t in idx],[d['legal'][t] for t in idx])
            previous=old[i][s]
            new=diagnostics(d['rows'][i],s,e)
            results.append(dict(row=i,law=s,original=previous,separate=new))
    counts=dict(rows=len(subset),original_flips=len(flips),retained_same_direction=sum(bool(x['original']['side']) and x['original']['side']==x['separate']['side'] for x in results),
      differing_sides=sum(x['original']['side']!=x['separate']['side'] for x in results),
      different_supports=sum(a!=b for x in results for a,b in zip(x['original']['masks'],x['separate']['masks'])),
      total_supports=len(results)*2,max_gold_probability_change=max(abs(a-b) for x in results for a,b in zip(x['original']['hit'],x['separate']['hit'])))
    dump('separate-results.json',dict(summary=counts,cases=results))
    print(counts,flush=True)
if __name__=='__main__':main()
