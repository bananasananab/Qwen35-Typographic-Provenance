import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import argparse,sys,json,time,hashlib,concurrent.futures
from pathlib import Path
import numpy as np
REPO_ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO_ROOT/'src'/'core'))
from readout_fit import group_folds,auc_count2,LAMBDAS,choose_lambda
OUT=REPO_ROOT/'runs'/'conflict_probe'/'adapted'; FAM=('U1','U2','U4')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def job(task):
 arm,seed,layer=task; started=time.perf_counter()
 rows=[json.loads(s) for s in open('runs/answer-readout-v01/cloud-run/rows.jsonl',encoding='utf8')]
 rows=[r for r in rows if r['split']=='val' and r['assertion_direction'] is not None]
 g=np.array([r['source_group_id'] for r in rows]); source=np.array([r['label'] for r in rows]); fam=np.array([r['family'] for r in rows]); y=np.array([2*(r['label']!=r['assertion_direction'])-1 for r in rows]); folds=group_folds(g,source)
 sourcepath=(f'runs/answer-readout-v01/cloud-run/{arm}-language.npy' if seed==20261111 else f'runs/readout-seed-replication-v01/cloud-run/{arm}-{seed}-language.npy')
 a=np.load(sourcepath,mmap_mode='r'); x=(a[[r['index'] for r in rows],layer,:].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
 unique=sorted(set(g)); gi=np.searchsorted(unique,g); rng=np.random.Generator(np.random.PCG64(20261116)); flips=np.array([rng.integers(0,2,size=len(unique),dtype=np.int64,endpoint=False) for _ in range(20)])
 outcomes={}; params={}
 for scope in ('general',*FAM):
  keep=np.ones(len(y),bool) if scope=='general' else fam!=scope
  xx=x[keep]; yy=y[keep]; ff=fam[keep]; fold=folds[keep]; gg=gi[keep]; counts=np.zeros(7,dtype=np.int64); parts=[]
  for f in range(5):
   tr=fold!=f; te=~tr; xt=xx[tr]; mean=xt.mean(0); scale=xt.std(0); z=np.divide(xt-mean,scale,out=np.zeros_like(xt),where=scale!=0); zt=np.divide(xx[te]-mean,scale,out=np.zeros_like(xx[te]),where=scale!=0)
   eig,v=np.linalg.eigh(z.T@z); eig=np.maximum(eig,0); ty=yy[tr]; yp=ty[:,None] * (1-2*flips[:,gg[tr]].T) if scope=='general' else np.empty((len(ty),0)); labels=np.column_stack((ty,yp)); intercept=labels.mean(0); proj=v.T@z.T@(labels-intercept); testv=zt@v
   pred=intercept[0]+testv@(proj[:,0,None]/(eig[:,None]+len(ty)*np.array(LAMBDAS)))
   for family in FAM:
    sel=ff[te]==family
    if not sel.any(): continue
    target=yy[te][sel]==1
    for i in range(7): counts[i]+=auc_count2(pred[sel,i],target)
   if scope=='general': parts.append((te,eig,proj,testv,intercept,int(tr.sum())))
  chosen=choose_lambda(counts); perms=[]
  if scope=='general':
   per=[[] for _ in range(20)]
   for te,eig,proj,testv,intercept,n in parts:
    pred=intercept[1:]+testv@(proj[:,1:]/(eig[:,None]+n*chosen))
    ptarget=yy[te,None]*(1-2*flips[:,gg[te]].T)
    for family in FAM:
     sel=ff[te]==family
     for j in range(20):
      pos=ptarget[sel,j]==1; per[j].append(auc_count2(pred[sel,j],pos)/(2*int(pos.sum())*int((~pos).sum())))
   perms=[float(np.mean(p)) for p in per]
  mean=xx.mean(0); scale=xx.std(0); z=np.divide(xx-mean,scale,out=np.zeros_like(xx),where=scale!=0); eig,v=np.linalg.eigh(z.T@z); eig=np.maximum(eig,0); intercept=yy.mean(); coef=v@((v.T@z.T@(yy-intercept))/(eig+len(yy)*chosen))
  params[scope+'_mean']=mean; params[scope+'_scale']=scale; params[scope+'_coef']=coef; params[scope+'_intercept']=np.array(intercept)
  outcomes[scope]={'lambda':chosen,'cv_integer_count2':counts.tolist(),'permutation_auroc':perms,'permutation_mean':float(np.mean(perms)) if perms else None}
 path=OUT/f'{arm}-{seed}-{layer}-fit.npz'; np.savez_compressed(path,**params)
 detail={'model':arm,'seed':seed,'layer':layer,'source':sourcepath,'outcomes':outcomes,'parameter_file':str(path),'parameter_sha256':sha(path),'elapsed_seconds':time.perf_counter()-started}
 (OUT/f'{arm}-{seed}-{layer}-fit.json').write_text(json.dumps(detail,indent=2),encoding='utf8')
 return {'task':task,'seconds':detail['elapsed_seconds']}
if __name__=='__main__':
 parser=argparse.ArgumentParser(description='Fit general and leave-one-format-out conflict probes for adapted C/T/N models.')
 parser.add_argument('--out-dir',type=Path,default=OUT)
 parser.add_argument('--workers',type=int,default=4)
 args=parser.parse_args(); OUT=args.out_dir; OUT.mkdir(parents=True,exist_ok=True)
 t=time.perf_counter(); tasks=[(a,s,l) for a in 'ctn' for s in (20261111,20261112,20261113) for l in range(3)]
 print(json.dumps({'start':time.time(),'workers':args.workers,'threads':1,'tasks':len(tasks),'python':sys.executable,'numpy':np.__version__}),flush=True)
 with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
  for r in pool.map(job,tasks): print(json.dumps(r),flush=True)
 print(json.dumps({'total_seconds':time.perf_counter()-t}),flush=True)
