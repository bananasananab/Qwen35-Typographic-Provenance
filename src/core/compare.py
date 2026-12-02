"""Compare complete diagnostic runs; report differences without acceptance thresholds."""
import argparse,csv,json,math
from pathlib import Path

def compare(paths):
    runs=[]
    for path in paths:
        p=Path(path); meta=json.loads((p/'metadata.json').read_text(encoding='utf8'))
        with (p/'scores.csv').open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
        if meta['purpose']!='val-diagnostic-only' or len(rows)!=meta['rows'] or len({(r['id'],r['view']) for r in rows})!=len(rows): raise ValueError('Invalid run')
        if any(not all(math.isfinite(float(r[k])) for k in ('logit_a','logit_b','score')) for r in rows): raise ValueError('Nonfinite')
        runs.append((meta,rows))
    m0,r0=runs[0]
    for m,r in runs[1:]:
        if [(x['id'],x['view'],x['label']) for x in r]!=[(x['id'],x['view'],x['label']) for x in r0] or any(m[k]!=m0[k] for k in ('ids_sha256','weights_sha256','manifest_sha256','views','model_hashes_sha256','torch','cuda','device','python','transformers','numpy','pillow','tf32','deterministic','tail')): raise ValueError('Incomparable runs')
    return runs

def main():
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('--runs',nargs='+',required=True); a.add_argument('--out',type=Path,required=True); x=a.parse_args()
    if len(x.runs)<2: raise ValueError('Need at least two runs')
    runs=compare(x.runs); base=runs[0][1]; x.out.mkdir(parents=True,exist_ok=False)
    with (x.out/'differences.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.writer(f); w.writerow(['id','view','reference_run','comparison_run','reference_batch','comparison_batch','delta_a','delta_b','delta_score'])
        for j,(meta,rows) in enumerate(runs[1:],1):
            for b,r in zip(base,rows): w.writerow([b['id'],b['view'],x.runs[0],x.runs[j],runs[0][0]['batch_size'],meta['batch_size'],*(float(r[k])-float(b[k]) for k in ('logit_a','logit_b','score'))])
    (x.out/'summary.json').write_text(json.dumps({'policy':'No tolerance or automatic selection','runs':[{'path':p,**m} for p,(m,_) in zip(x.runs,runs)]},indent=2),encoding='utf8')
if __name__=='__main__': main()
