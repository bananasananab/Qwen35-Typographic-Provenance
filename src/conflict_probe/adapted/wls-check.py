import numpy as np,importlib.util
from pathlib import Path
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
fast=load('fast','runs/conflict-probe-v01/producer/wls-fast.py'); sc=load('sc','runs/conflict-probe-v01/producer/stats-core.py')
rng=np.random.default_rng(130); ng=120; group=np.repeat(np.arange(ng),3); n=len(group); z=rng.normal(size=(n,7)); z[:,0]=(group>=80); z[:,1]=np.tile([0,1,0],ng); z[:,2]=np.tile([0,0,1],ng); z[:,5]=z[:,3]*z[:,4]; q=rng.normal(size=n); m=rng.normal(size=n)+.3*q; base=np.where(group<80,1,2); mult=np.vstack([np.ones(ng,dtype=int),rng.integers(0,4,size=(10,ng))]); result=fast.residual_correlations(q,m,z,group,base,mult)
reference=np.array([sc.wls(q,m,z,base*w[group])[0] for w in mult]); diff=np.max(np.abs(reference-result)); assert diff<1e-8,diff
print('PASS sufficient-statistics WLS vs explicit weighted SVD, maximum difference',diff)
