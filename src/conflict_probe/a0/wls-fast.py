import numpy as np
from importlib.util import spec_from_file_location,module_from_spec
s=spec_from_file_location('sc','runs/conflict-probe-v01/producer/stats-core.py'); sc=module_from_spec(s); s.loader.exec_module(sc)
def residual_correlations(q,m,z,group,base,multiplicities,return_reasons=False):
 # Construct uncentered sufficient matrices for each group; preserve original continuous columns.
 x=np.column_stack((np.ones(len(q)),z,q,m)); k=x.shape[1]; ng=multiplicities.shape[1]
 suff=np.zeros((ng,k*k),dtype=np.float64)
 for a in range(k):
  for b in range(a,k):
   v=np.bincount(group,weights=base*x[:,a]*x[:,b],minlength=ng); suff[:,a*k+b]=v; suff[:,b*k+a]=v
 output=np.full(len(multiplicities),np.nan); reason=np.full(len(multiplicities),'',dtype='<U32')
 for start in range(0,len(multiplicities),256):
  c=multiplicities[start:start+256].astype(float)@suff; raw=c.reshape(-1,k,k); total=raw[:,0,0]; raw=raw/total[:,None,None]
  # center/standardize continuous rS,rA,product,clean margin,q,m
  T=np.broadcast_to(np.eye(k),(len(raw),k,k)).copy(); bad=np.zeros(len(raw),bool)
  for j in (4,5,6,7,8,9):
   var=raw[:,j,j]-raw[:,0,j]**2; bad|=var<=0; sd=np.sqrt(np.maximum(var,np.finfo(float).tiny)); T[:,0,j]=-raw[:,0,j]/sd; T[:,j,j]=1/sd
  std=np.einsum('bji,bjk,bkl->bil',T,raw,T,optimize=True); G=std[:,:8,:8]; cross=std[:,:8,8:]; eig=np.linalg.eigvalsh(G); rankbad=eig[:,0]<=eig[:,-1]*1e-24
  reason[start:start+len(raw)][bad]='zero variance'
  # Direct SVD adjudicates every near-singular design.
  # Typical design is far from singular; use a direct SVD fallback when near numerical rank boundary.
  near=eig[:,0]<=eig[:,-1]*1e-10
  good=~(bad|near)
  if good.any():
   beta=np.linalg.solve(G[good],cross[good]); R=std[good,8:,8:]-np.einsum('bji,bjk->bik',cross[good],beta); v=R[:,0,0]*R[:,1,1]; ok=(R[:,0,0]>1e-12)&(R[:,1,1]>1e-12); vals=np.full(good.sum(),np.nan); vals[ok]=R[ok,0,1]/np.sqrt(v[ok]); output[start:start+len(raw)][good]=vals; reason[start:start+len(raw)][good]=np.where(ok,'','residual variance')
  for i in np.flatnonzero(near & ~bad):
   mult=multiplicities[start+i]; result,why=sc.wls(q,m,z,base*mult[group]); output[start+i]=np.nan if result is None else result; reason[start+i]=why or ''
 return (output,reason) if return_reasons else output


