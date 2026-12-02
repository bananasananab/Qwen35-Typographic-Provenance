import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import json, time, sys, platform, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('src/core').resolve()))
from readout_fit import group_folds, fit_path, predict, auc_count2, LAMBDAS, choose_lambda
start=time.perf_counter()
rows=[json.loads(line) for line in open('runs/answer-readout-v01/cloud-run/rows.jsonl',encoding='utf8')]
val=[r for r in rows if r['split']=='val' and r['assertion_direction'] is not None]
groups=sorted({r['source_group_id'] for r in val})[:100]
selected=[r for r in val if r['source_group_id'] in groups]
a=np.load('runs/answer-readout-v01/cloud-run/a0-language.npy',mmap_mode='r')
def decode(idx):
    return (a[idx,0,:].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
x=decode([r['index'] for r in selected]); y=np.array([2*(r['label'] != r['assertion_direction'])-1 for r in selected]); fam=np.array([r['family'] for r in selected]); folds=group_folds([r['source_group_id'] for r in selected],[r['label'] for r in selected])
counts1=np.zeros(7,dtype=np.int64); counts2=counts1.copy(); maxdiff=0.
for f in range(5):
    tr=folds!=f; te=~tr; xt=x[tr]; yt=y[tr]; mean=xt.mean(0); scale=xt.std(0); z=np.divide(xt-mean,scale,out=np.zeros_like(xt),where=scale!=0); zt=np.divide(x[te]-mean,scale,out=np.zeros_like(x[te]),where=scale!=0)
    e,v=np.linalg.eigh(z.T@z); e=np.maximum(e,0); rhs=v.T@z.T@(yt-yt.mean()); g=yt.mean()+zt@v@(rhs[:,None]/(e[:,None]+len(yt)*np.array(LAMBDAS)))
    s=np.column_stack([predict(m,x[te]) for m in fit_path(xt,yt,LAMBDAS)])
    maxdiff=max(maxdiff,float(np.max(np.abs(s-g))))
    for family in ('U1','U2','U4'):
        sel=fam[te]==family
        for i in range(7):
            counts1[i]+=auc_count2(s[sel,i],y[te][sel]==1); counts2[i]+=auc_count2(g[sel,i],y[te][sel]==1)
print(json.dumps({'kind':'fixed-val-gram-svd-cv','groups':groups,'rows':len(selected),'max_abs_prediction_diff':maxdiff,'svd_cv_count2':counts1.tolist(),'gram_cv_count2':counts2.tolist(),'svd_lambda':choose_lambda(counts1),'gram_lambda':choose_lambda(counts2),'elapsed_seconds':time.perf_counter()-start,'python':sys.executable,'numpy':np.__version__,'blas_threads':1},indent=2),flush=True)


assert maxdiff <= 1e-8 and np.array_equal(counts1,counts2) and choose_lambda(counts1)==choose_lambda(counts2)
