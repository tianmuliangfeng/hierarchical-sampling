"""Independent replay of hit probabilities and the support decomposition in Figure 2."""
from pathlib import Path
import json, os, math, hashlib
from collections import defaultdict
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]/"reproducibility"
SRC=BASE/'data'/'scores'/'cpu'
REF=json.loads((BASE/'results'/'pass_at_m_audit.json').read_text())['models']
SHA=json.loads((SRC/'assembly_audit.json').read_text())['sha256']
BUDGETS=[1,2,3,4,5,6,7,8,9,10,20,50,100,'inf']
def laws(r):
    w=r['probabilities']
    ids=list(range(4))
    if r['task']=='ag_news':
        ids.sort(key=r['slot_to_semantic'].__getitem__)
    ids.sort(key=lambda i:-w[i])
    a=[float(w[i]).as_integer_ratio() for i in ids]
    z=max(q for _,q in a)
    x=[p*(z//q) for p,q in a]
    s=sum(x)
    k=next(i for i in range(4) if x[i]>=9*sum(x[i+1:]))
    t=next(i for i in range(4) if 10*sum(x[:i+1])>=9*s)
    h=x[:k]+[sum(x[k:])]+[0]*(3-k)
    f=x[:t+1]+[0]*(3-t)
    assert k>=t and sum(h)==s
    q=np.asarray([[v/s for v in h],[v/sum(f) for v in f],[v/s for v in x]])
    assert (q[0] - q[1]) @ q[2] < 2e-14
    return q,ids.index(r['gold_slot'])
def one(r):
    q,g=laws(r)
    metrics=[]
    for m in BUDGETS:
        with np.errstate(divide='ignore'):
            prob=(q>0).astype(float) if m=='inf' else -np.expm1(m*np.log1p(-q))
        h,f,w=prob[:,g]
        diff=h-f
        metrics.extend([h,f,w,diff,diff if f==0 else 0,diff if f>0 else 0,
                        h-w,(prob[0]-prob[1])@q[2],float(g==0),float(g<(4 if m=='inf' else m))])
    return np.asarray(metrics)
def task(rows,seed):
    groups=defaultdict(list)
    strata={}
    for r in rows:
        key=r['group_id']
        groups[key].append(one(r))
        strata[key]=r['gold_semantic'] if r['task']=='ag_news' else 0
    ids=sorted(groups)
    means=np.asarray([np.mean(groups[g],axis=0) for g in ids])
    rng=np.random.default_rng(seed)
    boot=np.zeros((10000,len(ids)))
    for label in sorted(set(strata.values())):
        which=[i for i,g in enumerate(ids) if strata[g]==label]
        n=len(which)
        boot[:,which]=rng.multinomial(n,np.full(n,1/n),size=len(boot))
    return means.mean(axis=0), (boot/len(ids))@means
def main():
    if not __debug__: raise RuntimeError("Enable assertions")
    out={}
    for model in ('qwen15','lfm12'):
        rows=[]
        for s in range(2):
            p=SRC/f'{model}-{s}.jsonl'
            assert hashlib.sha256(p.read_bytes()).hexdigest()==SHA[p.name]
            rows.extend(r for r in map(json.loads,p.read_text().splitlines()) if r['split']=='test')
        assert len(rows)==len({r['prompt_sha256'] for r in rows})==2560
        x,b=task([r for r in rows if r['task']=='belebele'],20261128)
        y,c=task([r for r in rows if r['task']=='ag_news'],20261228)
        vals=np.vstack([(x+y)/2,np.quantile((b+c)/2,[.025,.975],axis=0)])*100
        names=["huff","flat","raw","net","new","shared","vs_raw","model","greedy","top_m"]
        out[model]={}
        for m,stats in zip(BUDGETS,vals.reshape(3,len(BUDGETS),-1).transpose(1,2,0)):
            d=out[model][str(m)]=dict(zip(names,stats.tolist()))
            assert abs(d['new'][0]+d['shared'][0]-d['net'][0])<1e-10
            for field,ref in [('net','gold'),('model','model')]:
                budgets=REF[model]['pooled']['flat'][ref]['budgets']
                if str(m) in budgets:
                    record=budgets[str(m)]
                    assert np.allclose(d[field],[record['delta_pp'],*record['ci95_pp']],atol=1e-10,rtol=0)
            if m in [1,3,10,'inf']:
                print(model,m,{key:round(d[key][0],4) for key in names},
                      'H - Raw 95%',np.round(d['vs_raw'][1:],3))
    (HERE/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=="__main__":main()
