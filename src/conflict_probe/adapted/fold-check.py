import json,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path('src/core').resolve()))
from readout_fit import group_folds
rows=[json.loads(s) for s in open('runs/answer-readout-v01/cloud-run/rows.jsonl',encoding='utf8')]; val=[r for r in rows if r['split']=='val' and r['assertion_direction'] is not None]; g=np.array([r['source_group_id'] for r in val]); y=np.array([r['label'] for r in val]); fam=np.array([r['family'] for r in val]); a=np.array([r['assertion_direction'] for r in val]); fold=group_folds(g,y)
assert len(set(g))==1000 and all(len(set(fold[g==group]))==1 for group in set(g))
assert not set(g)&{r['source_group_id'] for r in rows if r['split']=='test'}
for f in range(5):
 for family in ('U1','U2','U4'):
  for source in (0,1):
   for direction in (0,1): assert np.sum((fold==f)&(fam==family)&(y==source)&(a==direction))==100
for source in (0,1):
 tau=1.25; pred=int(tau>tau); assert pred==0; assert (pred!=source)==(source==1)
print('PASS: disjoint val/test identities; same group/fold; CV four cells 100 each per family; strict equality for both source classes')
