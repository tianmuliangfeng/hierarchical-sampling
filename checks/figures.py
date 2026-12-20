"""Regenerate the two plots in scratch space. No system fonts are redistributed."""
from pathlib import Path
import hashlib, shutil, subprocess, tempfile, sys
import pdfplumber, reportlab
root=Path(__file__).resolve().parents[1]
source=root/'reproduction/baseline/arxiv-v3/experiments'
reference = {
    'trees': '9c680b7e8dcd4e99bf7dfe71276bb8ed6edf0f8f8eeecbb05db73d14caa9e966',
    'draws': 'dcc2ed8009dce9e5d9592b24161b7a1e8c91e6a6c599433f6a46031844634964',
}
print('ReportLab', reportlab.Version)
with tempfile.TemporaryDirectory() as tmp:
    out=Path(tmp)
    (out/'experiments/utility').mkdir(parents=True)
    for name in ['figures.py','utility/summary.json']:
        shutil.copyfile(source/name,out/'experiments'/name)
    subprocess.run([sys.executable,'-B','experiments/figures.py'],cwd=out,check=True)
    for name in ['trees','draws']:
        f=out/'source/figures'/(name+'.pdf')
        if hashlib.sha256(f.read_bytes()).hexdigest() != reference[name]:
            raise ValueError('Figure digest mismatch: '+name)
        with pdfplumber.open(f) as doc:
            page=doc.pages[0]
            faces={c['fontname'].split('+')[-1] for c in page.chars}
            assert faces=={'TimesNewRomanPSMT','TimesNewRomanPS-BoldMT'}
            for c in page.chars:
                assert 0<=c['x0']<=c['x1']<=page.width and 0<=c['top']<=c['bottom']<=page.height
            if name=='trees':
                assert page.lines and all(not l['width'] or not l['height'] for l in page.lines)
            print(name,'byte-identical',hashlib.sha256(f.read_bytes()).hexdigest(),
                  len(page.chars),'glyphs',len(page.lines),'lines',sorted(faces))
