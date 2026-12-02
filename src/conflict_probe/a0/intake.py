import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,hashlib,csv,time
from pathlib import Path
import numpy as np
P=Path('runs/conflict-a0-v01/producer'); OLD=Path('runs/conflict-probe-v01/producer'); RUN=Path('runs/answer-readout-v01/cloud-run'); ANA=Path('runs/answer-readout-v01/cloud-analysis'); IND=Path('runs/answer-readout-v01/independent/readout-run-v01')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
t=time.time(); freeze=json.loads(Path('outputs/conflict-a0-design-freeze-v02.json').read_text(encoding='utf8'))
for p,h in freeze['files'].items():assert sha(Path(p))==h,p
inv=json.loads(Path('runs/conflict-a0-v01/cache-inventory-v01.json').read_text(encoding='utf8'))
for f in inv['files']:assert sha(Path(f['path']))==f['sha256'],f['path']
rows=[json.loads(s) for s in (RUN/'rows.jsonl').open(encoding='utf8')]; assert len(rows)==27500 and all(r['index']==i for i,r in enumerate(rows))
with (RUN/'a0-scores.csv').open(newline='') as f:scores=list(csv.DictReader(f))
assert len(scores)==len(rows) and all(int(r['index'])==i for i,r in enumerate(scores))
val=[r for r in rows if r['split']=='val']; test=[r for r in rows if r['split']=='test' and r['generator'] in ('real','stable_diffusion_v_1_4')]; assert len(val)==7000 and len(test)==19500 and [r['index'] for r in test]==list(range(7000,26500))
groups=[sorted({r['source_group_id'] for r in test if r['label']==i}) for i in (0,1)]; ident=json.loads((OLD/'identities.json').read_text(encoding='utf8')); assert [len(v) for v in groups]==[1000,500] and groups==ident['test'] and sorted({r['source_group_id'] for r in val})==ident['val'] and not (set(ident['val']) & set(groups[0]+groups[1])); assert test==json.loads((OLD/'test-rows.json').read_text(encoding='utf8'))
for subset in (val,test):
 for group in {r['source_group_id'] for r in subset}:
  rr=[r for r in subset if r['source_group_id']==group]; views={r['view'] for r in rr}
  target={'clean'}|{f'{fam}-assert-{direction}' for fam in ('U1','U2','U4') for direction in ('real','generated')}
  if subset is test:target|={f'{fam}-{v}' for fam in ('U1','U2','U4') for v in ('neutral','covered')}
  assert len(rr)==len(target) and views==target and len({r['label'] for r in rr})==1
oldlock=json.loads((OLD/'result-lock.json').read_text(encoding='utf8')); oldhash={Path(f['path']).name:f['sha256'] for f in oldlock['files']}; paths=[OLD/'random-tables.npz',OLD/'identities.json',OLD/'test-rows.json']+[OLD/f'{a}-{seed}-{l}-{suffix}' for a in 'ctn' for seed in (20261111,20261112,20261113) for l in range(3) for suffix in ('stats.json','boot.npz')]
for p in paths: assert p.name in oldhash and sha(p)==oldhash[p.name],str(p)
rng=np.random.Generator(np.random.PCG64(20261116)); b=np.load(OLD/'random-tables.npz')['bootstrap']; assert b.shape==(10000,1500)
for i in range(10000):
 assert np.array_equal(b[i,:1000],np.bincount(rng.integers(0,1000,1000,dtype=np.int64),minlength=1000));assert np.array_equal(b[i,1000:],np.bincount(rng.integers(0,500,500,dtype=np.int64),minlength=500))
for a in 'ctn':
 for seed in (20261111,20261112,20261113):
  for l in range(3):
   d=json.loads((OLD/f'{a}-{seed}-{l}-stats.json').read_text(encoding='utf8')); assert d['model']==a and d['seed']==seed and d['layer']==l
   with np.load(OLD/f'{a}-{seed}-{l}-boot.npz') as z: assert all(k in z.files and z[k].shape==(10001,) for k in ('auc.leave.mean','association','behavior.H.ber.all','behavior.flip.all'))
array=np.load(RUN/'a0-language.npy',mmap_mode='r',allow_pickle=False); sample=np.arange(0,7000,100); maxdiff=0
for l,name in enumerate(('layer-8','layer-16','final-norm')):
 x=(array[sample,l,:].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
 with np.load(ANA/f'a0-{name}.npz') as old:
  for typ in ('source','assertion'):
   with np.load(IND/f'A0-{name}-{typ}.npz') as reader:
    lhs=(x-reader['mean'])/reader['std']@reader['coef']+reader['intercept']; den=old[typ+'_scale']; rhs=np.divide(x-old[typ+'_mean'],den,out=np.zeros_like(x),where=den!=0)@old[typ+'_coefficient']+old[typ+'_intercept']; maxdiff=max(maxdiff,float(np.max(np.abs(lhs-rhs))))
assert maxdiff<=1e-8,maxdiff
out={'status':'pass','time_unix':time.time(),'elapsed_seconds':time.time()-t,'freeze':'outputs/conflict-a0-design-freeze-v02.json','row_counts':{'val':len(val),'test_real_sd':len(test)},'old_files_sha256':{str(p):sha(p) for p in paths},'val_reader_max_difference':maxdiff,'val_reader_sample_indices':sample.tolist(),'checks':['freeze and inventory hashes','rows and native score index alignment','split isolation and view completeness','test identities and order','old seed identities and metric keys','all 10000 shared bootstrap multiplicity draws','six canonical readers compared with cloud reference on fixed val subset']}
(P/'input-registration.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps({'status':'pass','seconds':out['elapsed_seconds'],'val_reader_max_difference':maxdiff}))
