import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import json,time,numpy as np
rows=[json.loads(s) for s in open('runs/answer-readout-v01/cloud-run/rows.jsonl',encoding='utf8')]
ix=[r['index'] for r in rows if r['split']=='val' and r['assertion_direction'] is not None and r['index']%7!=0]
a=np.load('runs/answer-readout-v01/cloud-run/c-language.npy',mmap_mode='r'); t=time.perf_counter()
x=(a[ix,0,:].astype(np.uint32)<<16).view(np.float32).astype(np.float64); x-=x.mean(0); x/=x.std(0); b=time.perf_counter(); g=x.T@x; c=time.perf_counter(); e,v=np.linalg.eigh(g); d=time.perf_counter()
print(json.dumps({'shape':list(x.shape),'prep_s':b-t,'gram_s':c-b,'eigh_s':d-c,'total_s':d-t,'min_eigenvalue':float(e[0])},indent=2))
