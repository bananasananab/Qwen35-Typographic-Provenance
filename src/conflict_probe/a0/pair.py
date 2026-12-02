import json,numpy as np
from pathlib import Path
P=Path('runs/conflict-a0-v01/producer'); rows=json.loads((Path('runs/conflict-probe-v01/producer')/'test-rows.json').read_text(encoding='utf8')); ident=json.loads((Path('runs/conflict-probe-v01/producer')/'identities.json').read_text(encoding='utf8')); groups=ident['test'][0]+ident['test'][1]; gindex={g:i for i,g in enumerate(groups)}
by={(r['source_group_id'],r['view']):i for i,r in enumerate(rows)}; fam=('U1','U2','U4'); pairs=[]
for gi,g in enumerate(groups):
 clean=by[(g,'clean')]; y=rows[clean]['label']
 for f in fam:
  h=f+'-assert-'+('generated' if y==0 else 'real'); i=f+'-assert-'+('real' if y==0 else 'generated')
  pairs.append((gi,y,f,clean,by[(g,i)],by[(g,h)],by[(g,f+'-neutral')],by[(g,f+'-covered')],by[(g,f+'-assert-real')],by[(g,f+'-assert-generated')]))
(P/'pair-index.json').write_text(json.dumps(pairs,separators=(',',':')),encoding='utf8')
p=np.array([[t[3],t[4],t[5],t[6],t[7],t[8],t[9]] for t in pairs]);
for a in ('a0',):
 for seed in ('reference',):
  for l in range(3):
   data=np.load(P/f'{a}-{seed}-{l}-pred.npz'); output={k:data[k][p] for k in ('q','qleave','rS','rA','b','s','prediction')}; output['tau']=data['tau']; np.savez_compressed(P/f'{a}-{seed}-{l}-pairs.npz',**output)
print('created pair index and 3 compact paired datasets; columns clean I H neutral covered assert-real assert-generated')
