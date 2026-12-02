import json,importlib.util,numpy as np
from pathlib import Path
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
P=Path('runs/conflict-probe-v01/producer'); wf=load('wf',P/'wls-fast.py'); core=load('core',P/'stats-core.py'); rows=json.loads((P/'pair-index.json').read_text(encoding='utf8')); g=np.array([r[0] for r in rows]); y=np.array([r[1] for r in rows]); fam=np.array([r[2] for r in rows]); base=np.where(y==0,1,2); z=np.load(P/'c-20261111-0-pairs.npz'); r=z['rS'][:,2]; a=z['rA'][:,2]; tau=float(z['tau']); score=z['s']; q=z['q'][:,2]; m=(1-2*y)*(score[:,2]-tau); Z=np.column_stack((y,fam=='U2',fam=='U4',r,a,r*a,(1-2*y)*(score[:,0]-tau))); mult=np.vstack((np.ones((1,1500),dtype=np.uint16),np.load(P/'random-tables.npz')['bootstrap'][:10])); fast=wf.residual_correlations(q,m,Z,g,base,mult); direct=np.array([core.wls(q,m,Z,base*x[g])[0] for x in mult]); diff=float(np.max(np.abs(fast-direct))); assert diff<=1e-8,diff
print(json.dumps({'check':'real test fixed first 10 frozen multiplicity draws plus point, fast sufficient statistics vs explicit SVD','max_abs_diff':diff,'passed':True},indent=2))
