import json, hashlib, importlib.util
from pathlib import Path
from fractions import Fraction
import numpy as np
P=Path('runs/conflict-a0-v01/producer'); OLD=Path('runs/conflict-probe-v01/producer')
spec=importlib.util.spec_from_file_location('st',P/'stats.py'); st=importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
lock=json.loads((OLD/'result-lock.json').read_text(encoding='utf8'))
expected={Path(f['path']).name:f['sha256'] for f in lock['files']}
result={'model':'A0 reference','ci_level':0.95,'layers':{},'paired_a0_minus_arm':{},'old_locked_files':{}}
for layer in range(3):
 info=json.loads((P/f'a0-reference-{layer}-stats.json').read_text(encoding='utf8'))
 fit=json.loads((P/f'a0-reference-{layer}-fit.json').read_text(encoding='utf8'))
 b=np.load(P/f'a0-reference-{layer}-boot.npz')
 p=fit['outcomes']['general']['permutation_auroc']; nums=[int(round(x*1200000)) for x in p]
 assert all(abs(x-n/1200000)<1e-12 for x,n in zip(p,nums))
 mean=Fraction(sum(nums),24000000)
 result['layers'][str(layer)]={'statistics':info,'fit':fit,'negative_control':{'per_draw_integer':nums,'denominator':1200000,'mean':st.frac(mean),'abnormal':mean<Fraction(45,100) or mean>Fraction(55,100)}}
 for arm in 'ctn':
  ds=[]
  for seed in (20261111,20261112,20261113):
   prefix=f'{arm}-{seed}-{layer}'
   for suffix in ('stats.json','boot.npz'):
    f=OLD/f'{prefix}-{suffix}'; digest=sha(f); assert digest==expected[f.name]; result['old_locked_files'][str(f)]=digest
   ds.append((json.loads((OLD/f'{prefix}-stats.json').read_text(encoding='utf8')),np.load(OLD/f'{prefix}-boot.npz')))
  contrast={}
  for k in (('auc.leave.mean','association','behavior.H.ber.all','behavior.flip.all') if layer==0 else ('auc.leave.mean','association')):
   if k in info['denominators']:
    den=info['denominators'][k]; assert all(d[0]['denominators'][k]==den for d in ds)
    value=st.exact_summary(3*b[k]-sum(d[1][k] for d in ds),3*den)
   else:value=st.cont_summary(b[k]-np.mean(np.stack([d[1][k] for d in ds]),axis=0))
   contrast[k]=value
  result['paired_a0_minus_arm'][f'{arm}.{layer}']=contrast
(P/'aggregate-statistics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
print('A0 descriptive results and paired fixed-model contrasts assembled')
