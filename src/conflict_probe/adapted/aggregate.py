import json,numpy as np,importlib.util
from fractions import Fraction
from pathlib import Path
P=Path('runs/conflict-probe-v01/producer'); spec=importlib.util.spec_from_file_location('st',P/'stats.py'); st=importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
files={}; control={}
for a in 'ctn':
 for seed in (20261111,20261112,20261113):
  for l in range(3):
   key=(a,seed,l); data=json.loads((P/f'{a}-{seed}-{l}-stats.json').read_text(encoding='utf8')); files[key]=(data,np.load(P/f'{a}-{seed}-{l}-boot.npz'))
   detail=json.loads((P/f'{a}-{seed}-{l}-fit.json').read_text(encoding='utf8'))['outcomes']['general']; nums=[int(round(x*1200000)) for x in detail['permutation_auroc']]; assert all(abs(x-n/1200000)<1e-12 for x,n in zip(detail['permutation_auroc'],nums)); m=Fraction(sum(nums),24000000); control[f'{a}.{seed}.{l}']={'permutation_count2_sum_over_15_strata':nums,'per_draw_denominator':1200000,'mean':st.frac(m),'abnormal':m<Fraction(45,100) or m>Fraction(55,100)}
result={'seed_aggregate':{},'arm_contrasts':{},'permutation_controls':control}
for a in 'ctn':
 for l in range(3):
  dat=[files[(a,s,l)] for s in (20261111,20261112,20261113)]; aggregate={}; common=dat[0][0]['summary'].keys()
  for k in common:
   arr=[d[1][k] for d in dat]; primary=a=='c' and l==0 and k in ('auc.leave.mean','association'); alpha=.0125 if primary else .025
   if k in dat[0][0]['denominators']:
    den=dat[0][0]['denominators'][k]; assert all(x[0]['denominators'][k]==den for x in dat); aggregate[k]=st.exact_summary(sum(arr),den*3,alpha)
   else: aggregate[k]=st.cont_summary(np.mean(np.stack(arr),axis=0),alpha)
   aggregate[k]['ci_level']=.975 if primary else .95
  result['seed_aggregate'][f'{a}.{l}']=aggregate
for l in range(3):
 for comp in ('c','n'):
  contrast={}
  for k in files[('t',20261111,l)][0]['summary']:
   if not (k.startswith('auc.') or k=='association'): continue
   pairs=[(files[('t',seed,l)],files[(comp,seed,l)]) for seed in (20261111,20261112,20261113)]
   diff=[a[1][k]-b[1][k] for a,b in pairs]
   if k in pairs[0][0][0]['denominators']:
    den=pairs[0][0][0]['denominators'][k]; contrast[k]=st.exact_summary(sum(diff),den*3)
   else: contrast[k]=st.cont_summary(np.mean(np.stack(diff),axis=0))
   contrast[k]['ci_level']=.95
  result['arm_contrasts'][f't-minus-{comp}.{l}']=contrast
main=result['seed_aggregate']['c.0']; auc=main['auc.leave.mean']; association=main['association']; seeds=[files[('c',s,0)][0]['summary'] for s in (20261111,20261112,20261113)]; no_abnormal=not any(control[f'c.{s}.0']['abnormal'] for s in (20261111,20261112,20261113));
result['primary']={'readout':{'passes':bool(auc['above_half'] and all(2*s['auc.leave.mean']['point']['numerator']>s['auc.leave.mean']['point']['denominator'] for s in seeds) and no_abnormal),'all_seeds_above_half':all(2*s['auc.leave.mean']['point']['numerator']>s['auc.leave.mean']['point']['denominator'] for s in seeds),'negative_controls_all_normal':no_abnormal},'association':{'passes':bool(association['ci'] is not None and association['direction'] in ('positive','negative') and all(s['association']['point'] is not None for s in seeds) and (all(s['association']['point']>0 for s in seeds) or all(s['association']['point']<0 for s in seeds))),'direction':association.get('direction')}}
(P/'aggregate-statistics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8'); print('assembled all seed averages, paired arm differences and two prespecified decisions')

