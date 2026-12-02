import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,json,time,concurrent.futures,importlib.util
from pathlib import Path
from fractions import Fraction
P=Path('runs/conflict-probe-v01/producer')
s=importlib.util.spec_from_file_location('wf',P/'wls-fast.py'); wf=importlib.util.module_from_spec(s);s.loader.exec_module(wf)
def frac(f): return {'numerator':f.numerator,'denominator':f.denominator,'value':float(f)}
def exact_summary(num,den,alpha=0.025):
 n=np.asarray(num,dtype=np.int64); arr=np.sort(n[1:]); assert len(arr)==10000
 def percentile(p):
  index=Fraction(9999)*p; lo=index.numerator//index.denominator; t=index-lo
  return Fraction(int(arr[lo]),den)*(1-t)+Fraction(int(arr[lo+1]),den)*t
 low,high=percentile(Fraction(str(alpha))),percentile(1-Fraction(str(alpha)))
 return {'point':frac(Fraction(int(n[0]),den)),'ci':[frac(low),frac(high)],'includes_zero':low<=0<=high,'above_half':low>Fraction(1,2),'na':0}
def cont_summary(v,alpha=.025):
 v=np.asarray(v); nans=int(np.sum(~np.isfinite(v[1:]))); valid=v[1:][np.isfinite(v[1:])]
 if not np.isfinite(v[0]) or nans>100: return {'point':None if not np.isfinite(v[0]) else float(v[0]),'ci':None,'na':nans,'status':'not estimable'}
 lo,hi=np.quantile(valid,[alpha,1-alpha]); critical=abs(lo)<=1e-8 or abs(hi)<=1e-8
 return {'point':float(v[0]),'ci':[float(lo),float(hi)],'na':nans,'conditional_finite_draws':nans>0,'direction':'numerically critical' if critical else ('positive' if lo>0 else 'negative' if hi<0 else 'includes zero')}
def auc_boot(score,target,group,base,mult):
 order=np.argsort(score,kind='stable'); x=score[order]; pos=target[order]; group=group[order]; base=base[order]; starts=np.r_[0,np.flatnonzero(x[1:]!=x[:-1])+1]; out=np.empty(len(mult),dtype=np.int64)
 for i in range(0,len(mult),128):
  w=mult[i:i+128,group].astype(np.int64)*base; p=np.add.reduceat(w*pos,starts,axis=1); n=np.add.reduceat(w*(~pos),starts,axis=1); out[i:i+len(w)]=np.sum(p*(2*np.cumsum(n,axis=1)-n),axis=1,dtype=np.int64)
 return out
def job(task):
 arm,seed,l=task; t=time.perf_counter(); pairs=json.loads((P/'pair-index.json').read_text(encoding='utf8')); g=np.array([p[0] for p in pairs]); y=np.array([p[1] for p in pairs]); fam=np.array([p[2] for p in pairs]); base=np.where(y==0,1,2); mult=np.vstack((np.ones((1,1500),dtype=np.uint16),np.load(P/'random-tables.npz')['bootstrap'])); z=np.load(P/f'{arm}-{seed}-{l}-pairs.npz'); tau=float(z['tau']); mult_f=mult.astype(np.float64); boots={}; dens={}; summary={}
 def discrete(name,values,selection,denfactor=1):
  coeff=np.bincount(g[selection],weights=(base*values)[selection],minlength=1500).astype(np.int64); denominator=int(np.sum(base[selection])*denfactor); n=np.rint(mult_f@coeff).astype(np.int64); boots[name]=n; dens[name]=denominator; summary[name]=exact_summary(n,denominator)
 def diff(name,a,b):
  assert dens[a]==dens[b]; n=boots[a]-boots[b]; boots[name]=n; dens[name]=dens[a]; summary[name]=exact_summary(n,dens[name])
 for family in ('U1','U2','U4'):
  sel=fam==family; gi=np.repeat(g[sel],2); bs=np.repeat(base[sel],2); target=np.tile([False,True],int(sel.sum()))
  for typ,key in (('general','q'),('leave','qleave'),('external','b')):
   score=z[key][sel][:,[1,2]].reshape(-1); n=auc_boot(score,target,gi,bs,mult); name=f'auc.{typ}.{family}'; boots[name]=n; dens[name]=8000000; summary[name]=exact_summary(n,8000000)
  diff('auc.general-minus-external.'+family,'auc.general.'+family,'auc.external.'+family)
 for typ in ('general','leave','external','general-minus-external'):
  keys=[f'auc.{typ}.{f}' for f in ('U1','U2','U4')]; name=f'auc.{typ}.mean'; boots[name]=sum(boots[k] for k in keys); dens[name]=24000000; summary[name]=exact_summary(boots[name],dens[name])
 pred=z['prediction']; s=z['s']; q=z['q']; error=pred!=y[:,None]; d=(1-2*y)*(s[:,2]-s[:,1]); direction=2*(s[:,6]>s[:,5])+(s[:,6]==s[:,5]); ties=(s[:,6]==s[:,5]).astype(int)
 for family in ('U1','U2','U4','all'):
  fs=(fam==family) if family!='all' else np.ones(len(y),bool)
  for j,view in enumerate(('clean','I','H','neutral','covered')):
   for source,name in ((0,'fpr'),(1,'fnr')):
    discrete(f'behavior.{view}.{name}.{family}',error[:,j],fs&(y==source))
   ka=f'behavior.{view}.fpr.{family}'; kb=f'behavior.{view}.fnr.{family}'; name=f'behavior.{view}.ber.{family}'
   # source denominators 1000/500 per family; LCM yields exact balanced BER
   a,b=boots[ka],boots[kb]; da,db=dens[ka],dens[kb]; common=np.lcm(da,db); boots[name]=a*(common//da)+b*(common//db); dens[name]=int(2*common); summary[name]=exact_summary(boots[name],dens[name])
  for var,values,factor in [('direction',direction,2),('ties',ties,1),('flip',pred[:,1]!=pred[:,2],1),('damage',(~error[:,1])&error[:,2],1),('repair',error[:,1]&(~error[:,2]),1),('clean-damage',(~error[:,0])&error[:,2],1),('conflict-fpr',q[:,1]>0,1),('conflict-fnr',q[:,2]<=0,1)]: discrete(f'behavior.{var}.{family}',values,fs,factor)
  kn=f'behavior.conflict-fpr.{family}'; kp=f'behavior.conflict-fnr.{family}'; kb=f'behavior.conflict-ber.{family}'; assert dens[kn]==dens[kp]; boots[kb]=boots[kn]+boots[kp]; dens[kb]=2*dens[kn]; summary[kb]=exact_summary(boots[kb],dens[kb])
  for a,b in [('H','I'),('H','neutral')]: diff(f'behavior.{a}-minus-{b}.ber.{family}',f'behavior.{a}.ber.{family}',f'behavior.{b}.ber.{family}')
  coeff=np.bincount(g[fs],weights=(base*d)[fs],minlength=1500); mean=mult_f@coeff/np.sum(base[fs]); boots[f'd.mean.{family}']=mean; summary[f'd.mean.{family}']=cont_summary(mean)
  ix=np.flatnonzero(fs); order=ix[np.argsort(d[ix],kind='stable')]; median=np.empty(len(mult));
  for start in range(0,len(mult),128):
   w=mult[start:start+128,g[order]].astype(np.int64)*base[order]; cum=np.cumsum(w,axis=1); target=np.sum(w,axis=1)/2; loc=np.argmax(cum>=target[:,None],axis=1); vals=d[order[loc]].copy(); eq=cum[np.arange(len(loc)),loc]==target
   # skip zero-weight entries when locating the next positive value
   for i in np.flatnonzero(eq):
    nxt=loc[i]+1
    while nxt<len(order) and w[i,nxt]==0: nxt+=1
    if nxt<len(order): vals[i]=(vals[i]+d[order[nxt]])/2
   median[start:start+len(w)]=vals
  boots[f'd.median.{family}']=median; summary[f'd.median.{family}']=cont_summary(median)
 rs=z['rS'][:,2]; ra=z['rA'][:,2]; m=(1-2*y)*(s[:,2]-tau); m0=(1-2*y)*(s[:,0]-tau); Z=np.column_stack((y,fam=='U2',fam=='U4',rs,ra,rs*ra,m0)); rho,reasons=wf.residual_correlations(q[:,2],m,Z,g,base,mult,return_reasons=True); boots['association']=rho; summary['association']=cont_summary(rho); summary['association']['na_reasons']={str(reason):int(np.sum(reasons==reason)) for reason in set(reasons) if reason}; summary['association']['point_na_reason']=str(reasons[0]) or None
 # model-conflict proxy by clean correctness and source
 proxy={}
 for source in (0,1):
  for clean_correct in (False,True):
   mask=(y==source)&((~error[:,0])==clean_correct); key=f'{source}.{int(clean_correct)}'; n=int(mask.sum()); proxy[key]={'pair_count':n,'image_count':n//3,'H_error_rate':float(error[mask,2].mean()) if n else None,'flip_rate':float((pred[mask,1]!=pred[mask,2]).mean()) if n else None,'q_H_mean':float(q[mask,2].mean()) if n else None}
 np.savez_compressed(P/f'{arm}-{seed}-{l}-boot.npz',**boots); result={'model':arm,'seed':seed,'layer':l,'summary':summary,'denominators':dens,'proxy':proxy,'seconds':time.perf_counter()-t}; (P/f'{arm}-{seed}-{l}-stats.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8'); return {'task':task,'seconds':result['seconds']}
if __name__=='__main__':
 tasks=[(a,s,l) for a in 'ctn' for s in (20261111,20261112,20261113) for l in range(3)]; t=time.perf_counter()
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  for r in pool.map(job,tasks):print(json.dumps(r),flush=True)
 print(json.dumps({'seconds':time.perf_counter()-t}),flush=True)



