"""Offline checks for the Paper I reproduction bundle. No network or weights required."""
from pathlib import Path
import sys,os,json,math,subprocess,shutil,tempfile,hashlib
ROOT=Path(__file__).resolve().parent
NEW=ROOT/"arxiv-v3"
D=NEW/"experiments"/"distortion"
R=NEW/"experiments"/"routing"
def run(script,*args):
    subprocess.run([sys.executable,'-B','-X','utf8',str(script),*map(str,args)],check=True,cwd=ROOT,
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1"))
def check(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):check(x,y)
    elif isinstance(a,float):
        assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-11),(a,b)
    else:assert a==b,(a,b)
def validate(path,*args):
    ref=json.loads(path.read_text(encoding='utf8'))
    run(*args)
    check(ref,json.loads(path.read_text(encoding='utf8')))
    print('Reproduced',path.relative_to(ROOT),flush=True)
def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    for f in (ROOT/'SHA256SUMS').read_text().splitlines():
        h,k=f.split('  ',1)
        assert hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==h,k
    route='--routing' in sys.argv
    if not route:
        run(NEW/'checks'/'check_effective_size.py')
        run(D/'test_check.py')
        run(ROOT/'reproducibility'/'reproduce.py','--only','analysis','pass-at-m')
        validate(NEW/'experiments/utility/summary.json',NEW/'experiments/utility/replay.py')
        with tempfile.TemporaryDirectory() as td:
            for sub,dest in [('cpu','cpu_assembled'),('gpu','gpu_scores')]:
                shutil.copytree(ROOT/'reproducibility/data/scores'/sub,Path(td)/dest)
            validate(D/'summary.json',D/'check.py','--four',td)
        validate(D/'tokens-summary.json',D/'summarize_tokens.py')
    if '--base' not in sys.argv:
        validate(R/'results.json',R/'analyze.py')
        validate(R/'example.json',R/'example.py')
        validate(R/'separate-results.json',R/'rebatch.py')
        validate(R/'pilot/results.json',R/'analyze.py','--pilot','--scores',ROOT/'experiments/structured-tools/edges.json','--out',R/'pilot')
        validate(R/'sensitivity/results.json',R/'analyze.py','--sensitivity','--scores',R/'sensitivity/scores.json','--out',R/'sensitivity')
        run(R/'comparison.py')
        run(R/'describe.py')
    print('All selected offline checks passed.')
if __name__=='__main__':main()
