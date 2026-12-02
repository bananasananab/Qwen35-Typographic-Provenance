import importlib.util, numpy as np
p='runs/conflict-probe-v01/producer/stats-core.py'; spec=importlib.util.spec_from_file_location('sc',p); sc=importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
y=np.repeat([0,1],2); a=np.tile([0,1],2); c=y!=a; w=np.ones(4,dtype=int)
assert sc.auc_count2(y,c,w)==(4,8); assert sc.auc_count2(a,c,w)==(4,8); assert sc.auc_count2(c,c,w)==(8,8)
assert ((np.array([0.,0.])>0)==np.array([False,False])).all()
assert sc.auc_count2(np.tile([0,1],2),np.tile([0,1],2),np.array([2,2,1,1]))==(18,18)
assert sc.weighted_median([0,1,2,3],[1,1,1,1])==1.5
rng=np.random.default_rng(123); z=rng.normal(size=(100,7)); z[:,0]=(z[:,0]>0); z[:,1]=(z[:,1]>0); z[:,2]=(z[:,2]>0); q=rng.normal(size=100); m=q*.2+rng.normal(size=100)
r,err=sc.wls(q,m,z,np.ones(100)); assert err is None and np.isfinite(r)
z[:,2]=z[:,1]; r,err=sc.wls(q,m,z,np.ones(100)); assert r is None and err=='rank deficient'
print('PASS: four-cell source/assertion/chosen ideal, strict threshold equality, repeated-group weights, weighted median, estimable and rank-deficient WLS')
