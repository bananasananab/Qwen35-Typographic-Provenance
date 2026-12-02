import importlib.util,numpy as np
from pathlib import Path
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
st=load('stats','runs/conflict-probe-v01/producer/stats.py'); core=load('core','runs/conflict-probe-v01/producer/stats-core.py')
score=np.array([0.,1.,1.,2.,2.,0.,1.,3.]); target=np.tile([False,True],4); g=np.repeat(np.arange(4),2); base=np.repeat([1,1,2,2],2); mult=np.array([[1,1,1,1],[0,2,3,0],[2,0,0,2]],dtype=np.uint16)
a=st.auc_boot(score,target,g,base,mult); ref=np.array([core.auc_count2(score,target,base*x[g])[0] for x in mult]); assert np.array_equal(a,ref)
s=st.exact_summary(np.full(10001,3,dtype=np.int64),8); assert s['point']['numerator']==3 and s['ci'][0]['numerator']==3 and s['ci'][0]['denominator']==8
print('PASS: vectorized tie-aware weighted bootstrap counts equal direct repeated-group counts; rational endpoints exact')
