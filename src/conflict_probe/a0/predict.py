import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,time,csv,hashlib,concurrent.futures
from pathlib import Path
import numpy as np
P=Path('runs/conflict-a0-v01/producer'); F=('U1','U2','U4'); L=('layer-8','layer-16','final-norm')
def calc(params,name,x,suffix='coef'):
 mean=params[name+'_mean']; scale=params[name+'_scale']; coef=params[name+'_'+suffix]; inter=params[name+'_intercept']
 return np.divide(x-mean,scale,out=np.zeros_like(x),where=scale!=0)@coef+inter
def job(task):
 arm,seed,layer=task; t=time.perf_counter()
 rows=[json.loads(s) for s in open('runs/answer-readout-v01/cloud-run/rows.jsonl',encoding='utf8')]
 rows=[r for r in rows if r['split']=='test' and r['generator'] in ('real','stable_diffusion_v_1_4')]; idx=np.array([r['index'] for r in rows]); fam=np.array([r['family'] for r in rows]); assert len(idx)==19500
 path=f'runs/answer-readout-v01/cloud-run/{arm}-language.npy' if seed=='reference' else f'runs/readout-seed-replication-v01/cloud-run/{arm}-{seed}-language.npy'
 x=(np.load(path,mmap_mode='r')[idx,layer,:].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
 fit=np.load(P/f'{arm}-{seed}-{layer}-fit.npz'); oldbase='runs/answer-readout-v01/cloud-analysis' if seed=='reference' else 'runs/readout-seed-replication-v01/cloud-analysis'; prefix=arm if seed=='reference' else f'{arm}-{seed}'
 prior=np.load(f'{oldbase}/{prefix}-{L[layer]}-scores.npz')
 oldread={name:np.load(f'runs/answer-readout-v01/independent/readout-run-v01/A0-{L[layer]}-{name}.npz') for name in ('source','assertion')}
 q=calc(fit,'general',x); qleave=np.full(len(q),np.nan)
 for family in F:
  ix=fam==family; qleave[ix]=calc(fit,family,x[ix])
 rs=(x-oldread['source']['mean'])/oldread['source']['std']@oldread['source']['coef']+oldread['source']['intercept']; ra=(x-oldread['assertion']['mean'])/oldread['assertion']['std']@oldread['assertion']['coef']+oldread['assertion']['intercept']; delta=max(float(np.max(np.abs(rs-prior['source'][:19500]))),float(np.max(np.abs(ra-prior['assertion'][:19500]))))
 assert delta<=1e-8,delta
 csvpath=f'runs/answer-readout-v01/cloud-run/{arm}-scores.csv' if seed=='reference' else f'runs/readout-seed-replication-v01/cloud-run/{arm}-{seed}-scores.csv'
 with open(csvpath,newline='') as fh: scores=np.array([float(row['score']) for row in csv.DictReader(fh)])[idx]
 tau=float(json.load(open('runs/conflict-a0-v01/cache-inventory-v01.json',encoding='utf8'))['threshold']['tau']); pred=(scores>tau).astype(np.uint8)
 np.savez_compressed(P/f'{arm}-{seed}-{layer}-pred.npz',q=q,qleave=qleave,rS=rs,rA=ra,b=-rs*ra,s=scores,tau=np.array(tau),prediction=pred)
 return {'task':task,'old_readout_max_abs_diff':delta,'seconds':time.perf_counter()-t}
if __name__=='__main__':
 lock=json.loads((P/'fit-lock.json').read_text(encoding='utf8')); assert len(lock['fits'])==3
 for path,h in lock['parameter_files'].items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
 t=time.perf_counter(); tasks=[('a0','reference',l) for l in range(3)]
 with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
  for r in pool.map(job,tasks):print(json.dumps(r),flush=True)
 print(json.dumps({'seconds':time.perf_counter()-t}),flush=True)
